"""Loss functions for AECVAE.

Contribution 2 (β-TCVAE + contrastive): the standard KL term is decomposed
into mutual information, total correlation, and dimension-wise KL following
Chen et al. (2018), with the TC term up-weighted for disentanglement. A
property-aware InfoNCE term pulls latent codes of molecules with similar
property vectors together.
"""
import math
from typing import Dict

import torch
import torch.nn.functional as F


def reconstruction_loss(logits: torch.Tensor, target: torch.Tensor, pad_id: int) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=pad_id,
        reduction="mean",
    )


def gaussian_log_density(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """log N(z | mu, sigma^2). Broadcasts over arbitrary leading dims."""
    c = -0.5 * math.log(2 * math.pi)
    inv_var = torch.exp(-logvar)
    return c - 0.5 * logvar - 0.5 * (z - mu) ** 2 * inv_var


def beta_tcvae_kl(
    z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
    beta_mi: float, beta_tc: float, beta_dw: float, dataset_size: int,
):
    """Minibatch-weighted estimator (Chen et al., NeurIPS 2018).

    Decomposes E_q[log q(z|x) - log p(z)] into:
        MI:  E[log q(z|x) - log q(z)]
        TC:  E[log q(z) - sum_d log q(z_d)]
        DW:  E[sum_d log q(z_d) - log p(z_d)]
    """
    B, D = z.shape
    # log q(z|x) under each datapoint's own posterior — diag (B,)
    log_q_zx = gaussian_log_density(z, mu, logvar).sum(dim=1)
    # log q(z) ≈ logsumexp over batch of log q(z|x_j) - log(N*M); pairwise (B,B,D)
    z_exp = z.unsqueeze(1)             # (B,1,D)
    mu_exp = mu.unsqueeze(0)           # (1,B,D)
    logvar_exp = logvar.unsqueeze(0)   # (1,B,D)
    log_qz_mat = gaussian_log_density(z_exp, mu_exp, logvar_exp)      # (B,B,D)
    log_qz = torch.logsumexp(log_qz_mat.sum(dim=2), dim=1) - math.log(B * dataset_size)
    log_prod_qzd = (
        torch.logsumexp(log_qz_mat, dim=1) - math.log(B * dataset_size)
    ).sum(dim=1)
    log_p_z = gaussian_log_density(z, torch.zeros_like(z), torch.zeros_like(z)).sum(dim=1)

    mi = (log_q_zx - log_qz).mean()
    tc = (log_qz - log_prod_qzd).mean()
    dw = (log_prod_qzd - log_p_z).mean()
    total = beta_mi * mi + beta_tc * tc + beta_dw * dw
    return total, {"kl_mi": mi.detach(), "kl_tc": tc.detach(), "kl_dw": dw.detach()}


def free_bits(logvar: torch.Tensor, mu: torch.Tensor, min_nats: float) -> torch.Tensor:
    """Per-dim free-bits: clamp KL(q||p)_d below at `min_nats` to fight collapse."""
    kl_d = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # (B,D)
    return torch.clamp(kl_d, min=min_nats).sum(dim=1).mean()


def property_contrastive(
    z: torch.Tensor, props: torch.Tensor, temperature: float
) -> torch.Tensor:
    """InfoNCE on z, with similarity targets defined by property-vector closeness.

    For each anchor i, the positive is argmin_{j != i} ||props_i - props_j||.
    All other batch members serve as negatives.
    """
    B = z.size(0)
    if B < 3:
        return z.new_zeros(())
    z_n = F.normalize(z, dim=-1)
    sim = z_n @ z_n.t() / temperature              # (B,B)
    sim.fill_diagonal_(-1e9)

    p_dist = torch.cdist(props, props)             # (B,B)
    p_dist.fill_diagonal_(float("inf"))
    pos_idx = p_dist.argmin(dim=1)                 # (B,)
    return F.cross_entropy(sim, pos_idx)


def total_loss(
    out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
    cfg, pad_id: int, dataset_size: int, kl_weight: float,
):
    target = batch["ids"][:, 1:]
    rec = reconstruction_loss(out["logits"], target, pad_id)

    kl_term, kl_parts = beta_tcvae_kl(
        out["z"], out["mu"], out["logvar"],
        cfg.beta_mi, cfg.beta_tc, cfg.beta_dw, dataset_size,
    )
    fb = free_bits(out["logvar"], out["mu"], cfg.free_bits)
    kl_term = kl_term + 0.1 * fb                   # small weight; main anti-collapse role

    contr = property_contrastive(out["z"], batch["props"], cfg.contrastive_temp)
    prop_pred_loss = F.mse_loss(out["prop_pred"], batch["props"])

    loss = rec + kl_weight * kl_term + cfg.contrastive_weight * contr + cfg.prop_pred_weight * prop_pred_loss
    logs = {
        "loss": loss.detach(), "rec": rec.detach(),
        "kl": kl_term.detach(), "contr": contr.detach(),
        "prop_pred": prop_pred_loss.detach(), **kl_parts,
    }
    return loss, logs
