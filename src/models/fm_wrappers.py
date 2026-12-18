"""CBraMod and LaBraM loading and token extraction (vendored, unmodified MIT code in src/models/vendor).

Input convention (both models, confirmed in Week 1): 200 Hz, microvolts / 100, patches of 200
samples, shape (B, C, P, 200). Inputs are cast to float32 before the model (FFT inside CBraMod).
NaN (bad) channels are replaced by 0 and reported in a channel mask.
"""
from __future__ import annotations

import ast
import importlib
import re
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / "vendor"
WEIGHTS = ROOT / "data" / "weights"


def _cbramod_cls():
    cct = importlib.import_module("src.models.vendor.cbramod.criss_cross_transformer")
    pkg = sys.modules.setdefault("models", types.ModuleType("models"))
    sys.modules["models.criss_cross_transformer"] = cct
    pkg.criss_cross_transformer = cct
    return importlib.import_module("src.models.vendor.cbramod.cbramod").CBraMod


def load_cbramod(pretrained: bool = True, device: str = "cuda") -> nn.Module:
    """pretrained=False gives the A1 random-initialisation model (same architecture)."""
    model = _cbramod_cls()()
    if pretrained:
        sd = torch.load(WEIGHTS / "cbramod_pretrained_weights.pth", map_location="cpu")
        model.load_state_dict(sd)
    model.proj_out = nn.Identity()  # expose last-layer tokens (B, C, P, 200)
    return model.to(device)


def labram_vocab() -> list[str]:
    src = (VENDOR / "labram" / "utils.py").read_text(encoding="utf8")
    m = re.search(r"standard_1020\s*=\s*(\[.*?\])", src, re.S)
    return [s.upper() for s in ast.literal_eval(m.group(1))]


def labram_input_chans(ch_names: list[str]) -> list[int]:
    vocab = labram_vocab()
    return [0] + [vocab.index(c.upper()) + 1 for c in ch_names]


def load_labram(device: str = "cuda") -> nn.Module:
    mf = importlib.import_module("src.models.vendor.labram.modeling_finetune")
    model = mf.labram_base_patch200_200(pretrained=False, num_classes=0, init_values=0.1)  # layer scale as in run_class_finetuning; checkpoint gammas overwrite it
    ck = torch.load(WEIGHTS / "labram-base.pth", map_location="cpu")
    sd = ck.get("model", ck)
    sd = {k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")} or sd
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.missing_keys = missing  # recorded in constants.yaml during the Week-1 check
    return model.to(device).eval()


def to_patches(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (B, C, T200) float16/32 with NaN for bad channels -> (B, C, P, 200) float32, mask (B, C)."""
    x = x.float()
    mask = torch.isfinite(x).all(-1)
    x = torch.nan_to_num(x)
    b, c, t = x.shape
    p = t // 200
    return x[..., : p * 200].reshape(b, c, p, 200), mask


@torch.no_grad()
def cbramod_tokens(model: nn.Module, x200: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    patches, mask = to_patches(x200)
    with torch.autocast("cuda", enabled=False):
        return model(patches), mask


@torch.no_grad()
def labram_tokens(model: nn.Module, x200: torch.Tensor, ch_names: list[str], chunk_s: int = 16):
    """Patch tokens (B, C, P, 200); windows longer than 16 s are processed in 16-s chunks."""
    patches, mask = to_patches(x200)
    ic = labram_input_chans(ch_names)
    outs = []
    for s in range(0, patches.shape[2], chunk_s):
        part = patches[:, :, s:s + chunk_s]
        tok = model.forward_features(part, input_chans=ic, return_all_tokens=True)  # (B, 1 + C*P, d)
        outs.append(tok[:, 1:].reshape(part.shape[0], part.shape[1], part.shape[2], -1))
    return torch.cat(outs, 2), mask
