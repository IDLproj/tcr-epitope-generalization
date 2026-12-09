
import torch

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
#Assigns indices to amino acids, starting from 1
#0 is for padding
AA_TO_IDX = {}
for i, aa in enumerate(AMINO_ACIDS):
    AA_TO_IDX[aa] = i + 1

#Maximum lengths for TCR beta chain CDR3 and peptide sequences
MAXLEN_B3 = 23
MAXLEN_PEP = 16

#Encodes a sequence of amino acids into a tensor of indices, padding to the given maximum length
def encode_sequence(sequence: str, max_length: int) -> torch.Tensor:
    sequence = sequence.strip().upper()
    encoded = []
    for aa in sequence:
        encoded.append(AA_TO_IDX.get(aa, 0))
    padded = encoded + [0] * (max_length - len(encoded))
    return torch.tensor(padded, dtype=torch.long)
