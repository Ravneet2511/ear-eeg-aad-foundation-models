"""GPU smoke tests: weights load, token shapes, heads and B2 train one step, 8 GB memory headroom."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from src.models.b2_dilated import DilatedMM  # noqa: E402
from src.models.fm_wrappers import cbramod_tokens, labram_tokens, load_cbramod, load_labram  # noqa: E402
from src.models.heads import EnvelopeHead, mm_loss  # noqa: E402

CH = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8",
      "O1", "O2", "FC5", "FC1", "FC2", "FC6", "CP5", "CP1", "CP2", "CP6", "TP9", "TP10", "FT7", "FT8", "OZ"]


def _x(b=8, c=len(CH), secs=5):
    x = torch.randn(b, c, secs * 200, device="cuda") * 0.3
    x[0, 3] = float("nan")  # one bad channel -> masked
    return x


def test_cbramod_tokens_and_head_step():
    m = load_cbramod(pretrained=True)
    tok, mask = cbramod_tokens(m, _x())
    assert tok.shape == (8, len(CH), 5, 200) and torch.isfinite(tok).all()
    assert not mask[0, 3] and mask[1].all()
    head = EnvelopeHead().cuda()
    opt = torch.optim.AdamW(head.parameters(), 1e-3)
    cands = torch.randn(8, 2, 5 * 64, device="cuda")
    loss, logits = mm_loss(head(tok, mask), cands, torch.zeros(8, dtype=torch.long, device="cuda"))
    loss.backward()
    opt.step()
    assert logits.shape == (8, 2) and torch.isfinite(loss)


def test_cbramod_finetune_memory():
    torch.cuda.reset_peak_memory_stats()
    m = load_cbramod(pretrained=True).train()
    head = EnvelopeHead().cuda()
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), 1e-5)
    from src.models.fm_wrappers import to_patches
    p, mask = to_patches(_x(b=32, secs=10))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rec = head(m(p), mask)
    loss, _ = mm_loss(rec.float(), torch.randn(32, 2, 640, device="cuda"), torch.zeros(32, dtype=torch.long, device="cuda"))
    loss.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"CBraMod FT peak {peak:.2f} GiB (batch 32, 10 s, {len(CH)} ch)")
    assert peak < 7.0


def test_labram_tokens():
    m = load_labram()
    tok, mask = labram_tokens(m, _x(secs=20), CH)
    assert tok.shape[:3] == (8, len(CH), 20) and torch.isfinite(tok).all()


def test_b2_step():
    net = DilatedMM(n_channels=64).cuda()
    eeg, cands = torch.randn(16, 64, 320, device="cuda"), torch.randn(16, 2, 320, device="cuda")
    logits = net(eeg, cands)
    assert logits.shape == (16, 2)
    torch.nn.functional.cross_entropy(logits, torch.zeros(16, dtype=torch.long, device="cuda")).backward()
