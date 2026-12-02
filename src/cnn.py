
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset

from .encoding_cnn import (
    encode_sequence,
    MAXLEN_B3,
    MAXLEN_PEP,
)

SETTING_NAMES = {
    None: "full",
    "peptide": "receptor_only",
    "tcr": "peptide_only",
}


# --------------------------------------------------
# 1. Dataset
# --------------------------------------------------

class TCREpitopeDataset(Dataset):
    """
    Pass esm_cache/esm_dim to add frozen per-residue ESM-2 features; each
    item then also carries "tcr_esm" (MAXLEN_B3, esm_dim) and "peptide_esm"
    (MAXLEN_PEP, esm_dim). Leave them None for the original baseline.
    """

    def __init__(self, dataframe, esm_cache=None, esm_dim=None):
        self.df = dataframe.reset_index(drop=True).copy()

        required = {"B3", "peptide", "binder"}
        if not required.issubset(self.df.columns):
            raise ValueError(
                f"Missing columns: {required - set(self.df.columns)}"
            )

        self.tcrs = torch.stack([
            encode_sequence(seq, MAXLEN_B3)
            for seq in self.df["B3"]
        ])

        self.peptides = torch.stack([
            encode_sequence(seq, MAXLEN_PEP)
            for seq in self.df["peptide"]
        ])

        self.labels = torch.tensor(
            self.df["binder"].to_numpy(dtype=np.float32)
        )

        self.use_esm = esm_cache is not None
        self.esm_dim = esm_dim

        if self.use_esm:
            if esm_dim is None:
                raise ValueError("esm_dim is required when esm_cache is given")

            self.tcr_rows, self.tcr_index = self._index_embeddings(
                self.df["B3"], esm_cache
            )
            self.pep_rows, self.pep_index = self._index_embeddings(
                self.df["peptide"], esm_cache
            )

    @staticmethod
    def _index_embeddings(series, cache):
        """One stored embedding per unique sequence, indexed per row."""
        rows, position, index = [], {}, []

        for seq in series:
            if seq not in position:
                if seq not in cache:
                    raise KeyError(
                        f"sequence {seq!r} missing from the ESM cache; "
                        "rebuild the cache over every split"
                    )
                position[seq] = len(rows)
                rows.append(cache[seq])
            index.append(position[seq])

        return rows, torch.tensor(index, dtype=torch.long)

    def _pad_esm(self, embedding, tokens, maxlen):
        """
        Scatter residue embeddings into the positions encode_sequence marked
        valid (tokens != 0), leaving padding at zero. Taking the mask from
        the tokens keeps the two views aligned.
        """
        padded = torch.zeros(maxlen, self.esm_dim, dtype=torch.float32)

        valid = (tokens != 0).nonzero(as_tuple=True)[0]
        n = min(len(valid), embedding.shape[0])
        if n:
            padded[valid[:n]] = embedding[:n].float()

        return padded

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        tcr = self.tcrs[idx]
        peptide = self.peptides[idx]

        item = {
            "tcr": tcr,
            "peptide": peptide,
            "label": self.labels[idx],
        }

        if self.use_esm:
            item["tcr_esm"] = self._pad_esm(
                self.tcr_rows[self.tcr_index[idx]], tcr, MAXLEN_B3
            )
            item["peptide_esm"] = self._pad_esm(
                self.pep_rows[self.pep_index[idx]], peptide, MAXLEN_PEP
            )

        return item


# --------------------------------------------------
# 2. Sequence CNN encoder
# --------------------------------------------------

class SequenceEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim=16,
        num_filters=64,
        kernel_size=3,
        esm_dim=None,
        esm_proj_dim=64,
        esm_dropout=0.2,
        use_token_embedding=True,
    ):
        super().__init__()

        if not use_token_embedding and esm_dim is None:
            raise ValueError("need token embeddings, ESM features, or both")

        self.use_token_embedding = use_token_embedding
        in_channels = 0

        if use_token_embedding:
            self.embedding = nn.Embedding(
                num_embeddings=21,
                embedding_dim=embedding_dim,
                padding_idx=0,
            )
            in_channels += embedding_dim

        if esm_dim is not None:
            #1x1 conv compresses the frozen channels so 480/1280 ESM dims
            #don't swamp 16 learned dims, and the main conv stays small
            self.esm_proj = nn.Sequential(
                nn.Conv1d(esm_dim, esm_proj_dim, kernel_size=1),
                nn.ReLU(),
                nn.Dropout(esm_dropout),
            )
            in_channels += esm_proj_dim
        else:
            self.esm_proj = None

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=num_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

        self.relu = nn.ReLU()

    def forward(self, x, esm=None):
        valid = x != 0

        features = []

        if self.use_token_embedding:
            features.append(self.embedding(x).transpose(1, 2))

        if self.esm_proj is not None:
            if esm is None:
                raise ValueError("encoder built with esm_dim but got no esm")
            projected = self.esm_proj(esm.transpose(1, 2))
            #zero padded positions so the projection bias can't leak into
            #the max-pool
            projected = projected * valid.unsqueeze(1).to(projected.dtype)
            features.append(projected)

        x = torch.cat(features, dim=1) if len(features) > 1 else features[0]

        x = self.relu(self.conv(x))

        x = x.masked_fill(
            ~valid.unsqueeze(1),
            torch.finfo(x.dtype).min,
        )

        x = x.max(dim=2).values

        return x


# --------------------------------------------------
# 3. Dual-branch CNN
# --------------------------------------------------

class DualBranchCNN(nn.Module):
    def __init__(
        self,
        embedding_dim=16,
        num_filters=64,
        kernel_size=3,
        hidden_dim=64,
        dropout=0.3,
        ablate=None,
        esm_dim=None,
        esm_proj_dim=64,
        esm_dropout=0.2,
        use_token_embedding=True,
    ):
        super().__init__()

        encoder_kwargs = dict(
            embedding_dim=embedding_dim,
            num_filters=num_filters,
            kernel_size=kernel_size,
            esm_dim=esm_dim,
            esm_proj_dim=esm_proj_dim,
            esm_dropout=esm_dropout,
            use_token_embedding=use_token_embedding,
        )

        self.tcr_encoder = SequenceEncoder(**encoder_kwargs)
        self.peptide_encoder = SequenceEncoder(**encoder_kwargs)

        self.classifier = nn.Sequential(
            nn.Linear(num_filters * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.ablate = ablate
        self.uses_esm = esm_dim is not None

    def forward(self, tcr, peptide, tcr_esm=None, peptide_esm=None):
        tcr_features = self.tcr_encoder(tcr, tcr_esm)
        peptide_features = self.peptide_encoder(peptide, peptide_esm)

        if self.ablate == "peptide":
            peptide_features = torch.zeros_like(peptide_features)
        elif self.ablate == "tcr":
            tcr_features = torch.zeros_like(tcr_features)
        combined = torch.cat(
            [tcr_features, peptide_features],
            dim=1,
        )

        logits = self.classifier(combined)

        return logits.squeeze(-1)


# --------------------------------------------------
# 4. Training
# --------------------------------------------------

def _unpack(batch, device):
    """
    Split a batch into model inputs and labels. The ESM tensors are only
    present when the dataset was built with a cache, so this keeps the
    loops identical for both settings.
    """
    inputs = {
        "tcr": batch["tcr"].to(device),
        "peptide": batch["peptide"].to(device),
    }

    if "tcr_esm" in batch:
        inputs["tcr_esm"] = batch["tcr_esm"].to(device)
        inputs["peptide_esm"] = batch["peptide_esm"].to(device)

    labels = batch["label"].to(device) if "label" in batch else None
    return inputs, labels


def train_model(
    model,
    train_loader,
    val_loader,
    epochs=15,
    learning_rate=1e-3,
    device="cpu",
    patience=4,
    weight_decay=0.0
):
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        #only trainable parameters; ESM lives outside this module, so
        #nothing frozen can reach the optimizer
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay
    )

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(epochs):
        #Training
        model.train()
        total_loss = 0
        total_samples = 0

        for batch in train_loader:
            inputs, labels = _unpack(batch, device)

            optimizer.zero_grad()

            logits = model(**inputs)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

        train_loss = total_loss / total_samples

        #Validation
        model.eval()
        val_total_loss = 0
        val_total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                inputs, labels = _unpack(batch, device)

                logits = model(**inputs)
                loss = criterion(logits, labels)

                val_total_loss += loss.item() * len(labels)
                val_total_samples += len(labels)

        val_loss = val_total_loss / val_total_samples

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_weights)
    return model, history


# --------------------------------------------------
# 5. Prediction
# --------------------------------------------------

@torch.no_grad()
def predict(model, data_loader, device="cpu"):
    model.eval()
    model.to(device)

    predictions = []

    for batch in data_loader:
        inputs, _ = _unpack(batch, device)

        logits = model(**inputs)
        probabilities = torch.sigmoid(logits)

        predictions.extend(
            probabilities.cpu().numpy().tolist()
        )

    return np.asarray(predictions)
