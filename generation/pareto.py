"""NSGA-II non-dominated sorting for multi-objective scoring.

Used by RL fine-tuning: rollouts are ranked by Pareto front rather than scalar
reward, so the policy gradient pushes toward the *frontier* across all
objectives instead of trading them off via a scalar.
"""
from typing import List, Sequence

import numpy as np


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """a dominates b iff a >= b on all objectives and a > b on at least one.
    Convention: higher is better — pre-negate any "lower is better" objective."""
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.all(a >= b) and np.any(a > b))


def non_dominated_sort(objectives: np.ndarray) -> List[List[int]]:
    """Returns a list of fronts; each front is a list of indices into `objectives`.
    `objectives` shape: (N, M) — higher is better on every column."""
    N = objectives.shape[0]
    S = [[] for _ in range(N)]
    n = [0] * N
    fronts: List[List[int]] = [[]]
    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if dominates(objectives[p], objectives[q]):
                S[p].append(q)
            elif dominates(objectives[q], objectives[p]):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return fronts[:-1]


def pareto_rank_reward(objectives: np.ndarray) -> np.ndarray:
    """Maps each row to a reward in (0,1] based on its Pareto front rank.
    Front 0 → 1.0, front 1 → 1/2, front k → 1/(k+1)."""
    fronts = non_dominated_sort(objectives)
    rewards = np.zeros(len(objectives), dtype=np.float32)
    for k, front in enumerate(fronts):
        for idx in front:
            rewards[idx] = 1.0 / (k + 1)
    return rewards


def crowding_distance(objectives: np.ndarray, front: List[int]) -> np.ndarray:
    """NSGA-II crowding distance — used as a diversity tiebreaker within a front."""
    if not front:
        return np.zeros(0)
    F = objectives[front]
    n, m = F.shape
    dist = np.zeros(n)
    for k in range(m):
        order = np.argsort(F[:, k])
        dist[order[0]] = dist[order[-1]] = np.inf
        rng = F[order[-1], k] - F[order[0], k]
        if rng == 0:
            continue
        for i in range(1, n - 1):
            dist[order[i]] += (F[order[i + 1], k] - F[order[i - 1], k]) / rng
    return dist
