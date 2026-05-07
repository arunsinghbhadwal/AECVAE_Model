"""AECVAE: Attention-Enhanced CVAE with Classifier-Free Guidance.

Contribution 1 (CFG): the property condition is randomly dropped to a learned
"unconditional" embedding during training, enabling guidance at sampling time:
    logits = (1 + w) * logits_cond - w * logits_uncond
"""
import torch
import torch.nn as nn

from models.encoder import AttnEncoder
from models.decoder import AttnDecoder


class PropertyEmbed(nn.Module):
    """Maps property vector → conditioning embedding. Learns an unconditional
    token used by classifier-free guidance."""
    def __init__(self, n_props: int, cond_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_props, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.uncond = nn.Parameter(torch.zeros(cond_dim))

    def forward(self, props: torch.Tensor, drop_mask: torch.Tensor = None) -> torch.Tensor:
        c = self.mlp(props)
        if drop_mask is not None:
            # drop_mask: (B,) bool → True means use unconditional token
            uncond = self.uncond.expand_as(c)
            c = torch.where(drop_mask.unsqueeze(-1), uncond, c)
        return c

    def unconditional(self, batch_size: int, device) -> torch.Tensor:
        return self.uncond.unsqueeze(0).expand(batch_size, -1).to(device)


class PropertyPredictor(nn.Module):
    """Auxiliary head: predict properties from latent z (encourages information
    in z + provides MIG/SAP signal for disentanglement evaluation)."""
    def __init__(self, latent_dim: int, n_props: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.GELU(),
            nn.Linear(128, n_props),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class AECVAE(nn.Module):
    def __init__(self, cfg, vocab_size: int, pad_id: int):
        super().__init__()
        self.cfg = cfg
        self.pad_id = pad_id
        self.latent_dim = cfg.latent_dim
        self.n_props = len(cfg.property_names)
        cond_dim = cfg.embed_dim

        self.encoder = AttnEncoder(
            vocab_size, cfg.embed_dim, cfg.hidden_dim, cfg.latent_dim,
            cfg.n_attn_heads, cfg.enc_layers, cfg.dropout, pad_id,
        )
        self.decoder = AttnDecoder(
            vocab_size, cfg.embed_dim, cfg.hidden_dim, cfg.latent_dim, cond_dim,
            cfg.n_attn_heads, cfg.dec_layers, cfg.dropout, pad_id,
        )
        self.prop_embed = PropertyEmbed(self.n_props, cond_dim)
        self.prop_pred = PropertyPredictor(cfg.latent_dim, self.n_props)

    @staticmethod
    def reparam(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, ids, props, drop_prob: float = 0.0):
        mu, logvar, attn_w, enc_h = self.encoder(ids)
        z = self.reparam(mu, logvar)
        if drop_prob > 0:
            drop_mask = torch.rand(ids.size(0), device=ids.device) < drop_prob
        else:
            drop_mask = None
        cond = self.prop_embed(props, drop_mask)
        # Teacher forcing: input = ids[:, :-1], target = ids[:, 1:]
        enc_mask = ids.eq(self.pad_id)
        logits, _ = self.decoder(ids[:, :-1], z, cond, enc_h, enc_mask)
        prop_hat = self.prop_pred(z)
        return {
            "logits": logits,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "attn_w": attn_w,
            "prop_pred": prop_hat,
        }

    @torch.no_grad()
    def sample_prior(self, n: int, device) -> torch.Tensor:
        return torch.randn(n, self.latent_dim, device=device)
