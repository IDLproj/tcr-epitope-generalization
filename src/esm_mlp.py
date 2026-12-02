"""
ESM-2 classifier: mean-pooled frozen embeddings -> MLP or linear head.

This is the ESM model the project plan describes (mean pooling, then a
classifier on the concatenated TCR + peptide embeddings), and it is a
separate model from the CNN rather than a modification of it.

Both the Dataset and the model deliberately reuse the CNN's "tcr"/"peptide"
batch keys, so src.cnn.train_model and src.cnn.predict work on this model
unchanged - same early stopping, same best-weight restore, same history.

Mean pooling is over real residues only: the cached embeddings carry exactly
one row per residue (no padding, no <cls>/<eos>), so a plain .mean(0) is
already a masked mean.
"""

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset


# --------------------------------------------------
# 1. Dataset
# --------------------------------------------------

class ESMPooledDataset(Dataset):
    """
    Each item is {"tcr": (esm_dim,), "peptide": (esm_dim,), "label": ()}.

    Pooled vectors are computed once per *unique* sequence and indexed per
    row, which matters because TChard repeats epitopes heavily: 37 distinct
    epitopes across ~61k test rows.
    """

    def __init__(self, dataframe, esm_cache, esm_dim):
        self.df = dataframe.reset_index(drop=True).copy()

        required = {"B3", "peptide", "binder"}
        if not required.issubset(self.df.columns):
            raise ValueError(
                f"Missing columns: {required - set(self.df.columns)}"
            )

        self.esm_dim = esm_dim

        self.tcr_pool, self.tcr_index = self._pool(self.df["B3"], esm_cache)
        self.pep_pool, self.pep_index = self._pool(self.df["peptide"], esm_cache)

        self.labels = torch.tensor(
            self.df["binder"].to_numpy(dtype=np.float32)
        )

    @staticmethod
    def _pool(series, cache):
        """Mean-pool each unique sequence to one vector; index rows into it."""
        vectors, position, index = [], {}, []

        for seq in series:
            if seq not in position:
                if seq not in cache:
                    raise KeyError(
                        f"sequence {seq!r} missing from the ESM cache; "
                        "rebuild the cache over every split"
                    )
                vector = cache[seq].float()
                #a per-residue cache is (L, dim) and needs pooling; a
                #pre-pooled cache is already (dim,) and must not be touched
                if vector.dim() == 2:
                    vector = vector.mean(dim=0)
                vectors.append(vector)
                position[seq] = len(vectors) - 1
            index.append(position[seq])

        return torch.stack(vectors), torch.tensor(index, dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return {
            "tcr": self.tcr_pool[self.tcr_index[idx]],
            "peptide": self.pep_pool[self.pep_index[idx]],
            "label": self.labels[idx],
        }


# --------------------------------------------------
# 2. Classifier
# --------------------------------------------------

class ESMPooledClassifier(nn.Module):
    """
    head="linear" is logistic regression on the concatenated embeddings.
    head="mlp" adds one hidden layer. Those two are the configuration
    comparison the plan asks for; nothing else changes between them.

    ablate mirrors the CNN's semantics: "tcr" zeroes the TCR side (leaving
    peptide_only), "peptide" zeroes the peptide side (receptor_only).
    """

    def __init__(
        self,
        esm_dim,
        hidden_dim=256,
        dropout=0.3,
        head="mlp",
        ablate=None,
    ):
        super().__init__()

        if head not in ("linear", "mlp"):
            raise ValueError(f"head must be 'linear' or 'mlp', got {head!r}")
        if ablate not in (None, "tcr", "peptide"):
            raise ValueError(f"unknown ablate: {ablate!r}")

        in_features = esm_dim * 2

        if head == "linear":
            self.classifier = nn.Linear(in_features, 1)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        self.head = head
        self.ablate = ablate

    def forward(self, tcr, peptide):
        #zeroing after pooling matches the CNN ablation, which zeroes the
        #branch features rather than the inputs
        if self.ablate == "tcr":
            tcr = torch.zeros_like(tcr)
        elif self.ablate == "peptide":
            peptide = torch.zeros_like(peptide)

        combined = torch.cat([tcr, peptide], dim=1)

        return self.classifier(combined).squeeze(-1)


class FastLoader:
    """
    Batches straight out of three in-memory tensors.

    A torch DataLoader over ESMPooledDataset calls __getitem__ once per row
    and collates dicts in Python - 286k times an epoch - which dominates
    runtime because the model is only a 960->256->1 MLP. Slicing pre-stacked
    tensors instead turns minutes per epoch into seconds.

    Yields the same dict keys as the DataLoader it replaces, so
    src.cnn.train_model and src.cnn.predict work unchanged.
    """

    def __init__(self, dataset, batch_size, shuffle=False):
        self.tcr = dataset.tcr_pool[dataset.tcr_index]
        self.peptide = dataset.pep_pool[dataset.pep_index]
        self.labels = dataset.labels

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(self.labels)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = torch.randperm(self.n) if self.shuffle else torch.arange(self.n)

        for start in range(0, self.n, self.batch_size):
            idx = order[start : start + self.batch_size]
            yield {
                "tcr": self.tcr[idx],
                "peptide": self.peptide[idx],
                "label": self.labels[idx],
            }
