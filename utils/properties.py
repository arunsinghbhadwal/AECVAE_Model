"""RDKit-based molecular property calculation and normalization."""
from typing import List, Optional, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED

RDLogger.DisableLog("rdApp.*")

# Empirical normalization stats (ZINC-like). Used to scale property vectors to ~[0,1].
PROPERTY_STATS = {
    "logP": (2.5, 1.5),
    "MW": (350.0, 80.0),
    "TPSA": (75.0, 30.0),
    "QED": (0.6, 0.2),
    "SA": (3.0, 1.0),
}


def mol_from_smiles(smi: str) -> Optional[Chem.Mol]:
    if not smi:
        return None
    try:
        m = Chem.MolFromSmiles(smi)
        return m
    except Exception:
        return None


def compute_properties(smi: str, names: Sequence[str]) -> Optional[np.ndarray]:
    m = mol_from_smiles(smi)
    if m is None:
        return None
    out = []
    for n in names:
        try:
            out.append(_one_property(m, n))
        except Exception:
            return None
    return np.asarray(out, dtype=np.float32)


def _one_property(m: Chem.Mol, name: str) -> float:
    if name == "logP":
        return float(Crippen.MolLogP(m))
    if name == "MW":
        return float(Descriptors.MolWt(m))
    if name == "TPSA":
        return float(Descriptors.TPSA(m))
    if name == "QED":
        return float(QED.qed(m))
    if name == "SA":
        return _sa_score(m)
    raise KeyError(name)


def _sa_score(m: Chem.Mol) -> float:
    """Lightweight SA proxy: penalize ring complexity and large size."""
    n_atoms = m.GetNumHeavyAtoms()
    n_rings = m.GetRingInfo().NumRings()
    return 1.0 + 0.05 * n_atoms + 0.5 * n_rings  # bounded ~1-10 typically


def normalize_props(props: np.ndarray, names: Sequence[str]) -> np.ndarray:
    out = np.zeros_like(props, dtype=np.float32)
    for i, n in enumerate(names):
        mu, sd = PROPERTY_STATS.get(n, (0.0, 1.0))
        out[..., i] = (props[..., i] - mu) / sd
    return out


def denormalize_props(props: np.ndarray, names: Sequence[str]) -> np.ndarray:
    out = np.zeros_like(props, dtype=np.float32)
    for i, n in enumerate(names):
        mu, sd = PROPERTY_STATS.get(n, (0.0, 1.0))
        out[..., i] = props[..., i] * sd + mu
    return out


def morgan_fp(smi: str, n_bits: int = 1024, radius: int = 2):
    m = mol_from_smiles(smi)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)


def tanimoto(a, b) -> float:
    from rdkit import DataStructs
    return float(DataStructs.TanimotoSimilarity(a, b))
