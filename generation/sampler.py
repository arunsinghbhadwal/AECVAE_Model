"""Classifier-Free Guidance sampling and latent traversal.

Each decoding step blends conditional and unconditional logits:
    logits = (1 + w) * logits_cond - w * logits_uncond
A scale of w=0 reduces to vanilla CVAE sampling.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def _sample_token(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    if temperature != 1.0:
        logits = logits / temperature
    if top_k and top_k > 0:
        topk = torch.topk(logits, top_k, dim=-1)
        mask = torch.full_like(logits, float("-inf"))
        mask.scatter_(-1, topk.indices, topk.values)
        logits = mask
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def cfg_sample(
    model,
    tokenizer,
    n_samples: int,
    target_props: torch.Tensor,
    cfg_scale: float = 2.0,
    temperature: float = 1.0,
    top_k: int = 0,
    max_len: int = 100,
    z: Optional[torch.Tensor] = None,
) -> Tuple[List[str], torch.Tensor]:
    """Returns (decoded_strings, logprobs_sum). logprobs_sum is useful for RL."""
    device = next(model.parameters()).device
    if z is None:
        z = model.sample_prior(n_samples, device)
    if target_props.dim() == 1:
        target_props = target_props.unsqueeze(0).expand(n_samples, -1)
    target_props = target_props.to(device)

    cond = model.prop_embed(target_props)
    uncond = model.prop_embed.unconditional(n_samples, device)

    h_c = model.decoder.init_hidden(torch.cat([z, cond], dim=-1))
    h_u = model.decoder.init_hidden(torch.cat([z, uncond], dim=-1))

    tokens = torch.full((n_samples,), tokenizer.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(n_samples, dtype=torch.bool, device=device)
    seqs = [tokens.clone()]
    sum_logp = torch.zeros(n_samples, device=device)

    for _ in range(max_len - 1):
        logits_c, h_c = model.decoder.step(tokens, z, cond, h_c)
        logits_u, h_u = model.decoder.step(tokens, z, uncond, h_u)
        logits = (1.0 + cfg_scale) * logits_c - cfg_scale * logits_u
        next_tok = _sample_token(logits, temperature, top_k)
        # accumulate log-probs of chosen tokens (used by REINFORCE)
        logp = F.log_softmax(logits, dim=-1).gather(1, next_tok.unsqueeze(1)).squeeze(1)
        sum_logp = sum_logp + torch.where(finished, torch.zeros_like(logp), logp)

        next_tok = torch.where(finished, torch.full_like(next_tok, tokenizer.pad_id), next_tok)
        seqs.append(next_tok)
        finished = finished | next_tok.eq(tokenizer.eos_id)
        tokens = next_tok
        if bool(finished.all()):
            break

    seq_tensor = torch.stack(seqs, dim=1).cpu().tolist()
    decoded = [tokenizer.decode(ids) for ids in seq_tensor]
    return decoded, sum_logp


@torch.no_grad()
def latent_traversal(model, tokenizer, base_z, dim: int, values, target_props, cfg_scale: float = 2.0):
    """Sweep one latent dimension to inspect what it controls (interpretability)."""
    out = []
    for v in values:
        z = base_z.clone()
        z[:, dim] = v
        smis, _ = cfg_sample(model, tokenizer, z.size(0), target_props, cfg_scale=cfg_scale, z=z)
        out.append((float(v), smis))
    return out
