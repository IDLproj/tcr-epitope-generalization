"""
Frozen ESM-2 features for TCR (CDR3-beta) and peptide sequences.

Embeddings are computed once, cached to disk, and never updated during
training. Sequences are de-duplicated before embedding, which matters a lot
for TCR-epitope data: the same peptide typically appears in thousands of
rows, so the number of unique sequences is far smaller than the number of
examples.

Usage
-----
    python esm_features.py --csv data/train.csv data/val.csv data/test.csv \
        --out cache/esm2_35M.pt --model facebook/esm2_t12_35M_UR50D

Then in training code:

    from esm_features import load_cache
    cache, esm_dim = load_cache("cache/esm2_35M.pt")
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

#transformers is imported lazily inside ESMEmbedder so that load_cache(),
#which only needs torch, works on a machine without it installed


#Embedding dim per checkpoint
ESM_DIMS = {
    "facebook/esm2_t6_8M_UR50D": 320,
    "facebook/esm2_t12_35M_UR50D": 480,
    "facebook/esm2_t30_150M_UR50D": 640,
    "facebook/esm2_t33_650M_UR50D": 1280,
}

DEFAULT_MODEL = "facebook/esm2_t12_35M_UR50D"


class ESMEmbedder:
    """Wraps a frozen ESM-2 model and returns per-residue embeddings."""

    def __init__(self, model_name=DEFAULT_MODEL, device=None, half=True):
        from transformers import AutoTokenizer, EsmModel

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = EsmModel.from_pretrained(model_name)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        if half and self.device.startswith("cuda"):
            self.model = self.model.half()

        self.model = self.model.to(self.device)
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def embed(self, sequences, batch_size=64, max_length=1022):
        """
        Map each sequence to a (L, dim) float16 CPU tensor, one row per
        residue. The <cls> and <eos> vectors ESM adds are dropped so that
        row i corresponds to residue i of the input string.
        """
        #str() coerces numpy string scalars (pandas can hand those back) to
        #plain python str, so cache keys match df lookups and pickle cleanly
        unique = sorted({str(s) for s in sequences if s and not pd.isna(s)})
        out = {}

        for start in range(0, len(unique), batch_size):
            batch = unique[start : start + batch_size]

            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length + 2,  #room for <cls> and <eos> tokens
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}

            hidden = self.model(**enc).last_hidden_state  # (B, T, dim)

            for i, seq in enumerate(batch):
                length = min(len(seq), max_length)
                #Row 0 is <cls> --> residues occupy rows 1 .. length.
                residues = hidden[i, 1 : length + 1]
                out[seq] = residues.to(torch.float16).cpu()

            print(
                f"  embedded {min(start + batch_size, len(unique))}"
                f"/{len(unique)} unique sequences",
                flush=True,
            )

        return out


def build_cache(
    dataframes,
    out_path,
    columns=("B3", "peptide"),
    model_name=DEFAULT_MODEL,
    batch_size=64,
):
    """Embed every unique sequence across the given dataframes and save."""
    sequences = []
    for df in dataframes:
        for col in columns:
            if col not in df.columns:
                raise ValueError(f"column {col!r} not found in dataframe")
            sequences.extend(df[col].tolist())

    print(f"{len(sequences)} rows, loading {model_name} ...")
    embedder = ESMEmbedder(model_name=model_name)

    cache = embedder.embed(sequences, batch_size=batch_size)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_name": model_name, "dim": embedder.dim, "embeddings": cache},
        out_path,
    )

    n_bytes = sum(v.numel() * v.element_size() for v in cache.values())
    print(
        f"saved {len(cache)} embeddings "
        f"({n_bytes / 1e6:.1f} MB, dim={embedder.dim}) -> {out_path}"
    )
    return cache, embedder.dim


def load_cache(path):
    """
    Return (embeddings dict, embedding dim).

    weights_only=False because the file is a dict of metadata plus tensors,
    not a bare state_dict, and torch >= 2.6 defaults weights_only to True
    and refuses it. Only load caches this repo's build_cache produced.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["embeddings"], int(blob["dim"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--columns", nargs="+", default=["B3", "peptide"])
    args = parser.parse_args()

    dfs = [pd.read_csv(p) for p in args.csv]
    build_cache(
        dfs,
        args.out,
        columns=tuple(args.columns),
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()