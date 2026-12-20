"""P3 direct left/right probe on AV-GC-AAD (PROTOCOL.md section 2): predicts the attended side from EEG alone,
with no speech envelope, so it can only use spatial cues such as gaze and lateralised activity.

Features: log-variance of the 64 scalp channels (64-Hz base stream, 0.5-32 Hz, z-scored per trial) per
non-overlapping 5-s window. Label: attended side, flipped after the 300-s side swap; windows crossing the swap
are excluded. L2 logistic regression (torch, full batch), trained on the training listeners of each fold
(all conditions), C chosen from 4 values on the validation listeners; scored on the test listeners.

    python -m src.lr_probe
Output: reports/probes/lr_avgc_S-full.parquet (listener, trial, condition, part, correct).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import windows as W  # noqa: E402

WIN = 5
INV = pd.read_csv(ROOT / "data" / "inventory" / "avgc_trials.csv").set_index(["listener_id", "trial_id"])


def feats(trials):
    X, y, keys = [], [], []
    for t in trials:
        side0 = 1 if INV.loc[(t.listener, t.trial), "attended_side"] == "left" else 0
        cond = INV.loc[(t.listener, t.trial), "condition"]
        idx, _ = W.window_index([t], "base", WIN)
        for _, s in idx:
            x = t.x[:, s: s + WIN * W.ENV_FS]
            X.append(np.log(x.var(axis=1) + 1e-6))
            after = t.swap_s > 0 and s / W.ENV_FS >= t.swap_s
            y.append(1 - side0 if after else side0)
            keys.append((t.listener, t.trial, cond, s))
    return np.array(X, np.float32), np.array(y, np.float32), keys


def fit(X, y, lam):
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b)


def main():
    rows = []
    for fold in range(5):
        P = {p: feats(W.load_partition("avgc", fold, p, "S-full", "base")) for p in ("train", "val", "test")}
        mu, sd = P["train"][0].mean(0), P["train"][0].std(0) + 1e-6
        Z = {p: ((v[0] - mu) / sd, v[1], v[2]) for p, v in P.items()}
        best = max((1e-4, 1e-3, 1e-2, 1e-1), key=lambda lam: np.mean(
            ((Z["val"][0] @ fit(Z["train"][0], Z["train"][1], lam)[0]) > 0) == Z["val"][1]))
        w, b = fit(Z["train"][0], Z["train"][1], best)
        for part in ("val", "test"):
            pred = (Z[part][0] @ w + b) > 0
            rows += [dict(fold=fold, part=part, listener=k[0], trial=k[1], condition=k[2], start=k[3],
                          correct=int(p == yy), lam=best) for k, p, yy in zip(Z[part][2], pred, Z[part][1])]
        print(f"fold {fold}: lam {best}, test acc {np.mean([r['correct'] for r in rows if r['fold'] == fold and r['part'] == 'test']):.3f}", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "reports" / "probes" / "lr_avgc_S-full.parquet"
    df.to_parquet(out, index=False)
    print(df[df.part == "test"].groupby("condition").correct.mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
