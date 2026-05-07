"""Dataset wrapper: SMILES file → tokenized tensors + normalized properties."""
from typing import List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.properties import compute_properties, normalize_props
from data.tokenizer import Tokenizer


def read_smiles_file(path: str) -> List[str]:
    out = []
    with open(path) as f:
        for line in f:
            s = line.strip().split()[0] if line.strip() else ""
            if s:
                out.append(s)
    return out


class MolDataset(Dataset):
    def __init__(
        self,
        smiles: Sequence[str],
        tokenizer: Tokenizer,
        max_len: int,
        property_names: Sequence[str],
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.property_names = list(property_names)
        self.examples = []
        for smi in smiles:
            ids, length = tokenizer.encode(smi, max_len)
            if not ids:
                continue
            props = compute_properties(smi, self.property_names)
            if props is None:
                continue
            props = normalize_props(props, self.property_names)
            self.examples.append((np.asarray(ids, dtype=np.int64), length, props, smi))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx):
        ids, length, props, smi = self.examples[idx]
        return {
            "ids": torch.from_numpy(ids),
            "length": length,
            "props": torch.from_numpy(props),
            "smiles": smi,
        }


def collate(batch):
    ids = torch.stack([b["ids"] for b in batch])
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    props = torch.stack([b["props"] for b in batch])
    smiles = [b["smiles"] for b in batch]
    return {"ids": ids, "lengths": lengths, "props": props, "smiles": smiles}
