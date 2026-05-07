"""SELFIES / SMILES tokenizer with serializable vocab."""
import json
import os
from typing import List, Tuple

import selfies as sf

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL = [PAD, BOS, EOS, UNK]


class Tokenizer:
    def __init__(self, representation: str = "selfies"):
        assert representation in ("selfies", "smiles")
        self.representation = representation
        self.itos: List[str] = []
        self.stoi: dict = {}

    def fit(self, smiles_list: List[str]) -> None:
        token_set = set()
        for smi in smiles_list:
            tokens = self.tokenize(smi)
            if tokens is None:
                continue
            token_set.update(tokens)
        self.itos = list(SPECIAL) + sorted(token_set)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def tokenize(self, smi: str):
        if self.representation == "selfies":
            try:
                s = sf.encoder(smi)
                if s is None:
                    return None
                return list(sf.split_selfies(s))
            except Exception:
                return None
        # SMILES char-level (with two-char atoms handled)
        return _smiles_atomwise(smi)

    def detokenize(self, tokens: List[str]) -> str:
        if self.representation == "selfies":
            try:
                return sf.decoder("".join(tokens))
            except Exception:
                return ""
        return "".join(tokens)

    def encode(self, smi: str, max_len: int) -> Tuple[list, int]:
        tokens = self.tokenize(smi)
        if tokens is None:
            return [], 0
        ids = [self.stoi[BOS]]
        for t in tokens[: max_len - 2]:
            ids.append(self.stoi.get(t, self.stoi[UNK]))
        ids.append(self.stoi[EOS])
        length = len(ids)
        ids += [self.stoi[PAD]] * (max_len - length)
        return ids, length

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            t = self.itos[i]
            if t == EOS:
                break
            if t in (PAD, BOS):
                continue
            if t == UNK:
                continue
            toks.append(t)
        return self.detokenize(toks)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"representation": self.representation, "itos": self.itos}, f)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path) as f:
            data = json.load(f)
        tok = cls(representation=data["representation"])
        tok.itos = data["itos"]
        tok.stoi = {t: i for i, t in enumerate(tok.itos)}
        return tok


def _smiles_atomwise(smi: str) -> List[str]:
    """Minimal SMILES tokenizer: handles two-letter atoms, brackets, ring digits."""
    import re
    pattern = r"(\[[^\]]+\]|Br|Cl|Si|Se|@@|@|=|#|/|\\|\(|\)|\.|[A-Za-z]|\d)"
    return re.findall(pattern, smi)
