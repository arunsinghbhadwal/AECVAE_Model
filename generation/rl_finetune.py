"""Contribution 3: REINFORCE fine-tuning with Pareto-aware reward.

After pretraining the AECVAE on the ELBO, we fine-tune the decoder with
policy-gradient using a multi-objective reward (validity, QED, SA, property
hits). Rollouts are ranked by NSGA-II Pareto fronts; the rank-derived reward
keeps the policy moving toward the Pareto frontier rather than collapsing onto
a scalar trade-off.
"""
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from generation.pareto import pareto_rank_reward
from generation.sampler import cfg_sample
from utils.properties import compute_properties


def desirability(value: float, target: float, sigma: float) -> float:
    """Smooth Gaussian peaked at `target`; in [0,1]."""
    return float(np.exp(-((value - target) ** 2) / (2 * sigma ** 2)))


def score_molecule(smi: str, names: List[str], rl: C.RLConfig) -> np.ndarray:
    """Returns objective vector (higher better) for one molecule, or None if invalid."""
    props = compute_properties(smi, names + ["QED", "SA"])
    if props is None or smi == "":
        return None
    out = {n: v for n, v in zip(names + ["QED", "SA"], props)}
    targets = {"logP": rl.target_logP, "MW": rl.target_MW, "TPSA": rl.target_TPSA, "QED": rl.target_QED}
    sigmas = {"logP": 1.0, "MW": 50.0, "TPSA": 25.0, "QED": 0.15}
    obj = []
    for n in ["logP", "MW", "TPSA", "QED"]:
        if n in out:
            obj.append(desirability(out[n], targets[n], sigmas[n]))
    obj.append(1.0 - min(out["SA"] / 10.0, 1.0))   # synthesizability (higher = easier)
    return np.asarray(obj, dtype=np.float32)


def rl_finetune(model, tokenizer, device: str = "cpu", target_props: torch.Tensor = None) -> str:
    rl = C.RL
    if target_props is None:
        target_props = torch.zeros(len(C.MODEL.property_names), device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=rl.lr)
    baseline = 0.0  # EMA of mean reward

    for step in range(rl.epochs):
        model.train()
        smis, sum_logp = cfg_sample(
            model, tokenizer, rl.rollouts_per_step, target_props,
            cfg_scale=rl.cfg_scale, max_len=C.MODEL.max_len,
        )
        # Score rollouts
        objectives, valid_idx = [], []
        for i, s in enumerate(smis):
            obj = score_molecule(s, C.MODEL.property_names, rl)
            if obj is None:
                continue
            objectives.append(obj)
            valid_idx.append(i)

        if len(objectives) < 4:
            print(f"[rl] step {step+1}: too few valid rollouts ({len(objectives)}); skipping update")
            continue

        objectives = np.stack(objectives, axis=0)
        rewards_v = pareto_rank_reward(objectives)
        # Map back to full batch (invalid -> 0 reward)
        rewards = torch.zeros(rl.rollouts_per_step, device=device)
        for j, idx in enumerate(valid_idx):
            rewards[idx] = float(rewards_v[j])
        baseline = 0.9 * baseline + 0.1 * float(rewards.mean())
        advantage = rewards - baseline

        # REINFORCE objective: -E[A * log π(a|s)]
        pg_loss = -(advantage.detach() * sum_logp).mean()
        # Entropy bonus encourages exploration; sum_logp is the log-prob of the
        # *sampled* trajectory, so its negative is a stochastic estimate of -log π
        # — we add a small fraction back as an exploration term.
        entropy_proxy = -sum_logp.mean()
        loss = pg_loss - rl.entropy_bonus * entropy_proxy

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        valid_frac = len(valid_idx) / rl.rollouts_per_step
        front0 = float((rewards_v == 1.0).mean())
        print(f"[rl] step {step+1}/{rl.epochs} | valid={valid_frac:.2%} pareto-front0={front0:.2%} "
              f"mean_R={float(rewards.mean()):.3f} baseline={baseline:.3f} loss={float(loss):.3f}")

    os.makedirs(os.path.dirname(C.PATHS.rl_ckpt), exist_ok=True)
    torch.save({"model": model.state_dict(),
                "vocab_size": model.encoder.embed.num_embeddings,
                "pad_id": model.pad_id}, C.PATHS.rl_ckpt)
    print(f"[ckpt] saved -> {C.PATHS.rl_ckpt}")
    return C.PATHS.rl_ckpt
