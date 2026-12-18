"""M2-adapt: CBraMod adapted end to end with the B2 match-mismatch head (PROTOCOL.md 5, gate G1).

The backbone gives one token (d = 200) per channel per 1-s patch. A shared linear map turns each token
into F_MAPS feature maps of 64 samples (one second at 64 Hz), so the tokens become a 64-Hz multichannel
signal (B, C * F_MAPS, P * 64). Bad channels (mask False) are zeroed. That signal goes into the B2
network (DilatedMM: spatial conv, dilated EEG stack, learned envelope encoder, cosine similarity
matrix, dense layer), so the foundation model and B2 share the same decision head.

Recipes (chosen on validation listeners at G1):
  ft    all weights trainable, one learning rate.
  lpft  LP_EPOCHS epochs with the backbone frozen (head only), then all weights trainable with
        layer-wise learning-rate decay LAYER_DECAY per transformer layer from the top.
  lora  backbone frozen; rank-LORA_R updates (scale LORA_ALPHA / LORA_R) on the attention input and
        output projections and both feed-forward weights of every layer, added by parametrisation so
        the vendored code stays unmodified.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as P

from src.models.b2_dilated import DilatedMM

F_MAPS = 4
LP_EPOCHS = 2
LAYER_DECAY = 0.75
LORA_R = 8
LORA_ALPHA = 16
RECIPES = ("ft", "lpft", "lora")


class LoRADelta(nn.Module):
    """Parametrisation W -> W + (alpha / r) * B @ A, with B initialised to zero."""

    def __init__(self, out_f: int, in_f: int, r: int = LORA_R, alpha: int = LORA_ALPHA):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, in_f) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(out_f, r))
        self.scale = alpha / r

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w + self.scale * (self.B @ self.A)


def add_lora(backbone: nn.Module) -> None:
    dev = next(backbone.parameters()).device
    for p in backbone.parameters():
        p.requires_grad_(False)
    for layer in backbone.encoder.layers:
        for mha in (layer.self_attn_s, layer.self_attn_t):
            P.register_parametrization(mha, "in_proj_weight", LoRADelta(*mha.in_proj_weight.shape).to(dev))
            P.register_parametrization(mha.out_proj, "weight", LoRADelta(*mha.out_proj.weight.shape).to(dev))
        for lin in (layer.linear1, layer.linear2):
            P.register_parametrization(lin, "weight", LoRADelta(*lin.weight.shape).to(dev))
    backbone.to(dev)


class M2AdaptNet(nn.Module):
    def __init__(self, n_ch: int, recipe: str, pretrained: bool, dropout: float, device: str):
        super().__init__()
        from src.models.fm_wrappers import load_cbramod
        assert recipe in RECIPES, recipe
        self.recipe = recipe
        self.backbone = load_cbramod(pretrained=pretrained, device=device)
        if recipe == "lora":
            add_lora(self.backbone)
        self.t2s = nn.Linear(200, 64 * F_MAPS).to(device)
        self.mm = DilatedMM(n_ch * F_MAPS, dropout=dropout).to(device)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, C, T200), NaN = bad channel -> 64-Hz feature signal (B, C * F_MAPS, P * 64)."""
        from src.models.fm_wrappers import to_patches
        patches, mask = to_patches(x)
        tok = self.backbone(patches)  # (B, C, P, 200)
        b, c, p, _ = tok.shape
        s = self.t2s(tok).reshape(b, c, p, F_MAPS, 64)
        s = s * mask[:, :, None, None, None]
        return s.permute(0, 1, 3, 2, 4).reshape(b, c * F_MAPS, p * 64)

    def forward(self, x: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        return self.mm(self.features(x), cands)

    def head_params(self):
        return list(self.t2s.parameters()) + list(self.mm.parameters())

    def set_backbone_trainable(self, on: bool) -> None:
        if self.recipe == "lora":
            return
        for p in self.backbone.parameters():
            p.requires_grad_(on)

    def param_groups(self, lr: float, stage: int = 2) -> list[dict]:
        """Optimiser groups. lpft stage 1: head only; stage 2: layer-wise decay."""
        head = [{"params": self.head_params(), "lr": lr}]
        if self.recipe == "ft":
            return head + [{"params": list(self.backbone.parameters()), "lr": lr}]
        if self.recipe == "lora":
            return head + [{"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": lr}]
        if stage == 1:
            return head
        layers = self.backbone.encoder.layers
        n = len(layers)
        groups = [{"params": list(l.parameters()), "lr": lr * LAYER_DECAY ** (n - i)} for i, l in enumerate(layers)]
        groups.append({"params": list(self.backbone.patch_embedding.parameters()), "lr": lr * LAYER_DECAY ** (n + 1)})
        return head + groups
