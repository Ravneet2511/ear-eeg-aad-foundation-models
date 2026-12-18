"""Seeded training, early stopping, test-grid scoring and logging for B2, M2-FT and A1.

Models (PROTOCOL.md):
  b2    dilated-convolution match-mismatch network on the 64-Hz base stream
  m2ft  CBraMod (pretrained) + EnvelopeHead, all weights trainable, 200-Hz fm stream
  a1    same as m2ft from random initialisation
  m2adapt  CBraMod + B2 head (src/models/m2adapt.py), recipe ft | lpft | lora; --init random gives A1
Loss: cross-entropy over the candidates (B2: network logits; FM: cosine similarity / 0.1, heads.mm_loss).
Early stopping on validation accuracy over 5-s windows, patience 3; the best state is kept,
saved to data/checkpoints/<run_id>.pt and used for the test grid.
Test: B2 scores each grid window directly. FM models reconstruct each test trial in consecutive
5-s chunks (the training length) and decide every grid window by Pearson correlation
(evaluate.decide), so all window lengths share one reconstruction.
Outputs: reports/runs/<run_id>.parquet (one row per test window), reports/runs/<run_id>.json
(summary), reports/gpu_ledger.csv (one line per run), MLflow file store mlruns/.
A run whose summary JSON exists is skipped, so a stopped batch of runs resumes where it left off.

    python -m src.train --model m2ft --ds dtu2020 --setup S-full --fold 0 --seed 11 --block main
    python -m src.train ... --max-steps 50 --no-save      (trial run: timing and peak memory only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import windows as W  # noqa: E402
from src.evaluate import GRID_S, decide, ece, mesd  # noqa: E402
from src.models.b2_dilated import DilatedMM  # noqa: E402
from src.models.heads import TEMPERATURE, EnvelopeHead, mm_loss  # noqa: E402
from src.models.m2adapt import LP_EPOCHS, RECIPES, M2AdaptNet  # noqa: E402

DS_TAG = {"dtu2020": "dtu20", "earsaad": "earsaad", "avgc": "avgc"}
RUNS = ROOT / "reports" / "runs"
CKPT = ROOT / "data" / "checkpoints"
VALB = ROOT / "reports" / "g1_valb"  # content-disjoint validation scores (gate G1); never test data
LEDGER = ROOT / "reports" / "gpu_ledger.csv"
REGISTERED = ROOT / "configs" / "osf_registration.txt"  # holds the OSF DOI once the protocol is registered
DEFAULTS = {  # defaults; lr / wd / dropout come from the tuning studies
    "b2": dict(lr=1e-3, wd=1e-2, dropout=0.0, epochs=10, batch=64, layers=3, filters=16, spatial=8),
    "m2ft": dict(lr=1e-4, wd=5e-2, dropout=0.1, epochs=10, batch=32),
    "a1": dict(lr=3e-4, wd=5e-2, dropout=0.1, epochs=20, batch=32),
    "m2adapt": dict(lr=1e-4, wd=5e-2, dropout=0.1, epochs=10, batch=32),
}
DIRECT = ("b2", "m2adapt")  # models that score candidates directly (logits), not by reconstruction
PATIENCE = 3


class FMNet(nn.Module):
    def __init__(self, pretrained: bool, dropout: float, device: str):
        super().__init__()
        from src.models.fm_wrappers import load_cbramod
        self.backbone = load_cbramod(pretrained=pretrained, device=device)
        self.head = EnvelopeHead(200, 64, dropout).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, C, T200) with NaN channels -> reconstructed envelope (B, P*64)."""
        from src.models.fm_wrappers import to_patches
        patches, mask = to_patches(x)
        return self.head(self.backbone(patches), mask)


def model_tag(a) -> str:
    suf = ("mm" if getattr(a, "neg", "competing") == "shifted" else "") + \
        ("envonly" if getattr(a, "eeg_null", False) else "")
    if a.model != "m2adapt":
        return a.model + suf
    return ("a1a" if a.init == "random" else "m2a") + a.recipe + suf  # e.g. m2alpft, a1aft


def eeg_in(x, a):
    """Envelope-only control (KC5): EEG replaced by unit Gaussian noise, so any accuracy comes from
    the stimulus envelopes alone."""
    return torch.randn_like(x) if getattr(a, "eeg_null", False) else x


def run_id(a) -> str:
    return f"{a.block}_{model_tag(a)}_{DS_TAG[a.ds]}_{a.setup.lower().replace('-', '')}_f{a.fold}_s{a.seed}"


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build(a, n_ch: int, device: str) -> nn.Module:
    if a.model == "b2":
        return DilatedMM(n_ch, layers=a.layers, filters=a.filters, spatial=a.spatial, dropout=a.dropout).to(device)
    if a.model == "m2adapt":
        return M2AdaptNet(n_ch, a.recipe, a.init == "pretrained", a.dropout, device)
    return FMNet(pretrained=(a.model == "m2ft"), dropout=a.dropout, device=device)


def logits_of(model, a, x, c):
    if a.model in DIRECT:
        return model(x, c)
    recon = model(x)
    return mm_loss(recon, c, torch.zeros(len(c), dtype=torch.long, device=c.device))[1]


def to_dev(arrs, device):
    return [torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in arrs]


@torch.no_grad()
def val_acc(model, a, trials, stream, device) -> float:
    model.eval()
    idx, _ = W.window_index(trials, stream, W.TRAIN_WIN_S)
    hit = 0
    for k in range(0, len(idx), a.batch):
        x, c, y = W.batch(trials, idx[k:k + a.batch], stream, W.TRAIN_WIN_S, None)
        x, c = to_dev([x, c], device)
        x = eeg_in(x, a)
        hit += int((logits_of(model, a, x, c).argmax(1).cpu().numpy() == y).sum())
    return hit / max(len(idx), 1)


@torch.no_grad()
def test_rows(model, a, trials, stream, device) -> tuple[list[dict], dict]:
    model.eval()
    rows, excl = [], {}
    fs = W.STREAMS[stream][1]
    for w in GRID_S:
        idx, ex = W.window_index(trials, stream, w)
        excl[w] = ex
        if a.model in DIRECT:
            bs = a.batch if a.model == "b2" else max(1, a.batch * W.TRAIN_WIN_S // w)
            for k in range(0, len(idx), bs):
                x, c, y = W.batch(trials, idx[k:k + bs], stream, w, None)
                x, c = to_dev([x, c], device)
                x = eeg_in(x, a)
                p = F.softmax(model(x, c), 1).cpu().numpy()
                for (i, s), pi in zip(idx[k:k + bs], p):
                    rows.append(dict(listener=trials[i].listener, trial=trials[i].trial, win_s=w,
                                     start=s, correct=int(pi.argmax() == 0), p_max=float(pi.max())))
            continue
        for i, t in enumerate(trials):
            if not hasattr(t, "_recon"):
                t._recon = reconstruct(model, t, a, device, fs)
            sel = [s for j, s in idx if j == i]
            if not sel:
                continue
            L = w * W.ENV_FS
            rec = np.stack([t._recon[s:s + L] for s in sel])
            cand = np.stack([np.stack([t.ea[s:s + L], t.ec[s:s + L]]) for s in sel])
            choice, r = decide(rec, cand)
            p = torch.softmax(torch.from_numpy(r / TEMPERATURE), 1).numpy()
            for s, ch, pi in zip(sel, choice, p):
                rows.append(dict(listener=t.listener, trial=t.trial, win_s=w, start=s,
                                 correct=int(ch == 0), p_max=float(pi.max())))
    for t in trials:
        t.__dict__.pop("_recon", None)
    return rows, excl


def reconstruct(model, t, a, device, fs) -> np.ndarray:
    """Whole-trial envelope from consecutive 5-s chunks (last chunk: the remaining whole seconds)."""
    out = []
    n = t.n_sec
    starts = list(range(0, n, W.TRAIN_WIN_S))
    full = [s for s in starts if s + W.TRAIN_WIN_S <= n]
    for k in range(0, len(full), a.batch):
        x = np.stack([t.x[:, s * fs:(s + W.TRAIN_WIN_S) * fs] for s in full[k:k + a.batch]])
        out.append(model(torch.from_numpy(x).to(device)).cpu().numpy().reshape(-1))
    rest = n - len(full) * W.TRAIN_WIN_S
    if rest:
        s = len(full) * W.TRAIN_WIN_S
        x = t.x[None, :, s * fs:n * fs]
        out.append(model(torch.from_numpy(np.ascontiguousarray(x)).to(device)).cpu().numpy().reshape(-1))
    return np.concatenate(out)


def summarise(df: pd.DataFrame) -> dict:
    acc = df.groupby(["listener", "win_s"]).correct.mean().unstack()
    m = {l: float(mesd(list(acc.columns), list(acc.loc[l].values))[0]) for l in acc.index}
    return dict(mean_acc={int(k): round(float(v), 4) for k, v in acc.mean().items()},
                median_mesd=float(np.nanmedian(list(m.values()))), mesd=m,
                ece_5s=ece(df[df.win_s == 5].p_max, df[df.win_s == 5].correct))


def run(a) -> dict:
    rid = run_id(a)
    if a.score_val_b:
        a.no_test = True
        vb_path = VALB / f"{rid}.json"
        if vb_path.exists():
            print("skip (done):", rid, flush=True)
            return json.loads(vb_path.read_text())
    summ_path = RUNS / f"{rid}.json"
    if summ_path.exists() and not a.max_steps:
        print("skip (done):", rid, flush=True)
        return json.loads(summ_path.read_text())
    if not (a.no_test or a.max_steps or a.allow_test or REGISTERED.exists()):
        raise SystemExit(f"{rid}: test evaluation is blocked until OSF registration "
                         f"({REGISTERED.relative_to(ROOT)} missing); use --no-test (D-013)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(a.seed)
    rng = np.random.default_rng(a.seed)
    stream = "base" if a.model == "b2" else "fm"
    if a.model == "m2adapt":
        a.epochs = a.epochs + (LP_EPOCHS if a.recipe == "lpft" else 0)
    tr = W.load_partition(a.ds, a.fold, "train", a.setup, stream)
    va = W.load_partition(a.ds, a.fold, "val", a.setup, stream)
    if not tr or not va:
        raise SystemExit(f"{rid}: no trials for setup {a.setup}")
    model = build(a, tr[0].x.shape[0], device)
    lp = a.model == "m2adapt" and a.recipe == "lpft"
    if a.model == "m2adapt":
        if lp:
            model.set_backbone_trainable(False)
        opt = torch.optim.AdamW(model.param_groups(a.lr, stage=1 if lp else 2), weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best, best_state, bad, step, hist = -1.0, None, 0, 0, []
    for ep in range(a.epochs):
        if lp and ep == LP_EPOCHS:  # lpft stage 2: unfreeze with layer-wise decay; early stopping restarts
            model.set_backbone_trainable(True)
            opt = torch.optim.AdamW(model.param_groups(a.lr, stage=2), weight_decay=a.wd)
            bad = 0
        model.train()
        idx = W.train_epoch_index(tr, stream, rng)
        losses = []
        for k in range(0, len(idx), a.batch):
            x, c, y = W.batch(tr, idx[k:k + a.batch], stream, W.TRAIN_WIN_S, rng, neg=a.neg)
            x, c, y = to_dev([x, c, y], device)
            x = eeg_in(x, a)
            if a.model in DIRECT:
                loss = F.cross_entropy(model(x, c), y)
            else:
                loss = mm_loss(model(x), c, y)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            sec = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            res = dict(run_id=rid, trial=True, steps=step, sec=round(sec, 1),
                       sec_per_step=round(sec / step, 4), steps_per_epoch=int(np.ceil(len(idx) / a.batch)),
                       peak_gib=round(peak, 2), batch=a.batch, n_train_windows=len(idx))
            print(json.dumps(res), flush=True)
            return res
        v = val_acc(model, a, va, stream, device)
        hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_acc=v))
        print(f"{rid} epoch {ep} loss {np.mean(losses):.4f} val {v:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if v > best:
            best, bad = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE and not (lp and ep < LP_EPOCHS):
                break
    model.load_state_dict(best_state)
    if a.score_val_b:  # epoch chosen on the half-A cell; scored once on the content-disjoint cell
        vb = W.load_partition(a.ds, a.fold, "val_b", a.setup, stream)
        rows, _ = test_rows(model, a, vb, stream, device)
        df = pd.DataFrame(rows)
        VALB.mkdir(parents=True, exist_ok=True)
        df.to_parquet(VALB / f"{rid}.parquet", index=False)
        sec = time.time() - t0
        summ = dict(run_id=rid, model=model_tag(a), ds=a.ds, setup=a.setup, fold=a.fold, seed=a.seed,
                    lr=a.lr, wd=a.wd, dropout=a.dropout, epochs_run=len(hist), best_val=best,
                    history=hist, gpu_h=round(sec / 3600, 4), n_val_b_windows=len(df), **summarise(df))
        tmp = vb_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summ, indent=1))
        tmp.replace(vb_path)
        print(f"{rid} val_b: acc {summ['mean_acc']} ({sec / 60:.1f} min)", flush=True)
        return summ
    if a.no_test:
        sec = time.time() - t0
        return dict(run_id=rid, best_val=best, sec=sec, history=hist)
    te = W.load_partition(a.ds, a.fold, "test", a.setup, stream)
    rows, excl = test_rows(model, a, te, stream, device)
    sec = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    df = pd.DataFrame(rows)
    RUNS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RUNS / f"{rid}.parquet", index=False)
    if not a.no_save:
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, CKPT / f"{rid}.pt")
    summ = dict(run_id=rid, model=model_tag(a), ds=a.ds, setup=a.setup, fold=a.fold, seed=a.seed,
                lr=a.lr, wd=a.wd, dropout=a.dropout, batch=a.batch, epochs_run=len(hist), best_val=best,
                history=hist, wall_s=round(sec, 1), gpu_h=round(sec / 3600, 4), peak_gib=round(peak, 2),
                excluded={str(k): v for k, v in excl.items()}, n_test_windows=len(df), **summarise(df))
    tmp = summ_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summ, indent=1))
    tmp.replace(summ_path)
    new = not LEDGER.exists()
    with open(LEDGER, "a", encoding="utf-8") as f:
        if new:
            f.write("run_id,date,gpu_h,peak_gib\n")
        f.write(f"{rid},{time.strftime('%Y-%m-%d %H:%M')},{summ['gpu_h']},{summ['peak_gib']}\n")
    log_mlflow(summ)
    print(f"{rid} done: acc {summ['mean_acc']} median MESD {summ['median_mesd']:.1f} s, "
          f"{sec / 60:.1f} min, peak {peak:.2f} GiB", flush=True)
    return summ


def log_mlflow(summ: dict) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
        (ROOT / "mlruns").mkdir(exist_ok=True)
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlruns" / "mlflow.db").as_posix())
        mlflow.set_experiment(summ["run_id"].split("_")[0])
        with mlflow.start_run(run_name=summ["run_id"]):
            mlflow.log_params({k: summ[k] for k in ("model", "ds", "setup", "fold", "seed", "lr", "wd",
                                                    "dropout", "batch", "epochs_run")})
            mlflow.log_metrics({"best_val": summ["best_val"], "median_mesd": summ["median_mesd"],
                                "gpu_h": summ["gpu_h"], "peak_gib": summ["peak_gib"], "ece_5s": summ["ece_5s"],
                                **{f"acc_{k}s": v for k, v in summ["mean_acc"].items()}})
    except Exception as e:  # tracking must never lose a finished run
        print("mlflow logging failed:", e, flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(DEFAULTS))
    p.add_argument("--ds", required=True, choices=list(DS_TAG))
    p.add_argument("--setup", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--block", default="X")
    for k in ("lr", "wd", "dropout"):
        p.add_argument(f"--{k}", type=float)
    for k in ("epochs", "batch"):
        p.add_argument(f"--{k}", type=int)
    for k in ("layers", "filters", "spatial"):  # B2 capacity (gate G2 check); defaults = reference model
        p.add_argument(f"--{k}", type=int)
    p.add_argument("--recipe", choices=RECIPES, default="ft", help="m2adapt only")
    p.add_argument("--init", choices=["pretrained", "random"], default="pretrained", help="m2adapt only")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-test", action="store_true")
    p.add_argument("--eeg-null", action="store_true", help="envelope-only control: EEG -> noise")
    p.add_argument("--neg", choices=["competing", "shifted"], default="competing",
                   help="training negative: competing talker, or shifted same-stream segment (D-016)")
    p.add_argument("--score-val-b", action="store_true",
                   help="score the content-disjoint validation cell (G1); implies --no-test")
    p.add_argument("--allow-test", action="store_true", help="override the pre-registration guard (logged)")
    a = p.parse_args(argv)
    for k, v in DEFAULTS[a.model].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


if __name__ == "__main__":
    run(parse())
