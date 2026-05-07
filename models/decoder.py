"""GRU decoder with cross-attention back to encoder hidden states.

The latent z (optionally fused with a property embedding) initializes the
decoder hidden state; cross-attention to encoder states is used during teacher
forcing for richer reconstructions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        latent_dim: int,
        cond_dim: int,
        n_heads: int,
        n_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.z_to_h = nn.Linear(latent_dim + cond_dim, hidden_dim * n_layers)
        self.gru = nn.GRU(
            embed_dim + latent_dim + cond_dim, hidden_dim, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
        )
        self.cross_attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.enc_proj = nn.Linear(hidden_dim * 2, hidden_dim)  # bidirectional encoder → match
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim

    def init_hidden(self, z_cond: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.z_to_h(z_cond))
        return h.view(z_cond.size(0), self.n_layers, self.hidden_dim).transpose(0, 1).contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        z: torch.Tensor,
        cond: torch.Tensor,
        enc_hidden=None,
        enc_mask=None,
    ):
        z_cond = torch.cat([z, cond], dim=-1)
        h0 = self.init_hidden(z_cond)
        emb = self.embed(input_ids)
        zc_step = z_cond.unsqueeze(1).expand(-1, emb.size(1), -1)
        rnn_in = torch.cat([emb, zc_step], dim=-1)
        out, h = self.gru(rnn_in, h0)
        if enc_hidden is not None:
            kv = self.enc_proj(enc_hidden)
            ctx, _ = self.cross_attn(out, kv, kv, key_padding_mask=enc_mask)
            out = out + ctx
        logits = self.fc_out(out)
        return logits, h

    def step(self, token: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, h: torch.Tensor):
        z_cond = torch.cat([z, cond], dim=-1).unsqueeze(1)
        emb = self.embed(token).unsqueeze(1)
        rnn_in = torch.cat([emb, z_cond], dim=-1)
        out, h = self.gru(rnn_in, h)
        logits = self.fc_out(out.squeeze(1))
        return logits, h
