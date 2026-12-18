"""B2: dilated-convolution match-mismatch network, PyTorch re-implementation of the KU Leuven
auditory-EEG challenge baseline (Accou et al., EUSIPCO 2020; exporl/auditory-eeg-challenge-2024-code,
task1_match_mismatch/models/dilated_convolutional_model.py @ bd6b018). Architecture and defaults
match the reference: 1x1 spatial conv (8), 3 dilated conv layers (kernel 3, dilation 3**i, 16 filters,
ReLU, 'valid'), a shared dilated stack on each candidate envelope, cosine similarity over time
(16 x 16 matrix per candidate), a shared Dense(1) on the flattened matrix, softmax over candidates.
The similarity matrix does not depend on window length, so any window >= 27 samples can be scored.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedMM(nn.Module):
    def __init__(self, n_channels: int, layers: int = 3, kernel: int = 3, spatial: int = 8,
                 filters: int = 16, dropout: float = 0.0):
        super().__init__()
        self.spatial = nn.Conv1d(n_channels, spatial, 1)
        self.eeg = nn.ModuleList()
        self.env = nn.ModuleList()
        for i in range(layers):
            self.eeg.append(nn.Conv1d(spatial if i == 0 else filters, filters, kernel, dilation=kernel ** i))
            self.env.append(nn.Conv1d(1 if i == 0 else filters, filters, kernel, dilation=kernel ** i))
        self.drop = nn.Dropout(dropout)
        self.rf = 1 + (kernel - 1) * sum(kernel ** i for i in range(layers))  # receptive field, samples
        self.proj = nn.Linear(filters * filters, 1)

    def embed_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        x = self.spatial(eeg)
        for conv in self.eeg:
            x = F.relu(conv(x))
        return x  # (B, F, T')

    def embed_env(self, env: torch.Tensor) -> torch.Tensor:
        y = env
        for conv in self.env:
            y = F.relu(conv(y))
        return y

    def forward(self, eeg: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        """eeg (B, C, T); cands (B, K, T) -> logits (B, K)."""
        if eeg.shape[-1] < self.rf:  # deeper stacks: zero-pad windows shorter than the receptive field
            pad = self.rf - eeg.shape[-1]
            eeg, cands = F.pad(eeg, (0, pad)), F.pad(cands, (0, pad))
        x = F.normalize(self.drop(self.embed_eeg(eeg)), dim=-1)  # L2 over time, as Keras Dot(normalize=True)
        b, k, t = cands.shape
        y = F.normalize(self.embed_env(cands.reshape(b * k, 1, t)), dim=-1).reshape(b, k, x.shape[1], -1)
        cos = torch.einsum("bft,bkgt->bkfg", x, y)  # (B, K, F, F)
        return self.proj(cos.flatten(2)).squeeze(-1)
