"""Token-to-envelope reconstruction head and match-mismatch loss (PROTOCOL.md).

Foundation models output one token (d = 200) per channel per 1-s patch. The head pools channels
(attention weights in fine-tuned CBraMod/A1; PCA for the frozen probe) and maps the tokens of seconds
t-1, t, t+1 to the 64 envelope samples of second t (linear 3*d -> 64). Edge seconds use zero padding.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TEMPERATURE = 0.1


class ChannelAttentionPool(nn.Module):
    def __init__(self, d: int = 200):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, tok: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """tok (B, C, P, d), mask (B, C) True = valid -> (B, P, d)."""
        s = self.score(tok).squeeze(-1)  # (B, C, P)
        if mask is not None:
            s = s.masked_fill(~mask[:, :, None], float("-inf"))
        w = torch.softmax(s, dim=1)
        return (w[..., None] * tok).sum(1)


class EnvelopeHead(nn.Module):
    def __init__(self, d: int = 200, out_per_patch: int = 64, dropout: float = 0.0):
        super().__init__()
        self.pool = ChannelAttentionPool(d)
        self.drop = nn.Dropout(dropout)
        self.lin = nn.Linear(3 * d, out_per_patch)

    def forward(self, tok: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """tok (B, C, P, d) -> reconstructed envelope (B, P * 64)."""
        z = self.drop(self.pool(tok, mask))  # (B, P, d)
        zp = F.pad(z, (0, 0, 1, 1))  # zero patch before and after
        ctx = torch.cat([zp[:, :-2], zp[:, 1:-1], zp[:, 2:]], dim=-1)  # (B, P, 3d)
        return self.lin(ctx).flatten(1)


def mm_loss(recon: torch.Tensor, cands: torch.Tensor, label: torch.Tensor, temp: float = TEMPERATURE):
    """Cross-entropy over cosine similarities (centred, i.e. Pearson) between recon (B, T) and cands (B, K, T)."""
    r = F.normalize(recon - recon.mean(-1, keepdim=True), dim=-1)
    c = F.normalize(cands - cands.mean(-1, keepdim=True), dim=-1)
    logits = torch.einsum("bt,bkt->bk", r, c) / temp
    return F.cross_entropy(logits, label), logits
