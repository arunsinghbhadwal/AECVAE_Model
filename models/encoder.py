"""BiGRU encoder + multi-head self-attention pooling.

Returns latent posterior parameters (mu, logvar) and per-token attention
weights (used for interpretability and the disentanglement contrastive head).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        latent_dim: int,
        n_heads: int,
        n_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(
            embed_dim, hidden_dim, num_layers=n_layers,
            batch_first=True, bidirectional=True, dropout=dropout if n_layers > 1 else 0.0,
        )
        h2 = hidden_dim * 2
        self.attn = nn.MultiheadAttention(h2, n_heads, dropout=dropout, batch_first=True)
        # Learnable pooling query — one slot per latent "concept"
        self.query = nn.Parameter(torch.randn(1, 1, h2) * 0.02)
        self.norm = nn.LayerNorm(h2)
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

    def forward(self, ids: torch.Tensor):
        mask = ids.eq(self.pad_id)                        # (B,T) True where padded
        x = self.embed(ids)
        h, _ = self.gru(x)                                # (B,T,2H)
        q = self.query.expand(ids.size(0), -1, -1)        # (B,1,2H)
        ctx, attn_w = self.attn(q, h, h, key_padding_mask=mask, need_weights=True)
        ctx = self.norm(ctx.squeeze(1))                   # (B,2H)
        mu = self.fc_mu(ctx)
        logvar = self.fc_logvar(ctx).clamp(-10, 10)
        return mu, logvar, attn_w.squeeze(1), h           # attn_w: (B,T)
