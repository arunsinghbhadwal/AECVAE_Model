"""Generation quality metrics: validity, uniqueness, novelty, diversity."""
from typing import List, Sequence

import numpy as np
from rdkit import Chem

from utils.properties import morgan_fp, tanimoto


def canonical(smi: str):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    return Chem.MolToSmiles(m)


def validity(smis: Sequence[str]) -> float:
    if not smis:
        return 0.0
    return sum(1 for s in smis if canonical(s)) / len(smis)


def uniqueness(smis: Sequence[str]) -> float:
    canon = [canonical(s) for s in smis]
    canon = [c for c in canon if c]
    return len(set(canon)) / max(1, len(canon))


def novelty(generated: Sequence[str], reference: Sequence[str]) -> float:
    ref = {canonical(s) for s in reference if canonical(s)}
    gen = [canonical(s) for s in generated]
    gen = [c for c in gen if c]
    if not gen:
        return 0.0
    return sum(1 for c in gen if c not in ref) / len(gen)


def internal_diversity(smis: Sequence[str], k: int = 1) -> float:
    """1 - mean pairwise Tanimoto over Morgan FPs."""
    fps = [morgan_fp(s) for s in smis]
    fps = [f for f in fps if f is not None]
    if len(fps) < 2:
        return 0.0
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(tanimoto(fps[i], fps[j]))
    return 1.0 - (np.mean(sims) ** k)


def report(generated: Sequence[str], reference: Sequence[str] = ()) -> dict:
    return {
        "n": len(generated),
        "validity": validity(generated),
        "uniqueness": uniqueness(generated),
        "novelty": novelty(generated, reference) if reference else None,
        "diversity": internal_diversity([canonical(s) for s in generated if canonical(s)]),
    }
