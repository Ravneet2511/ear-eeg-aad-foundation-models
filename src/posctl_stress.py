"""Positive control (D-024): does our CBraMod pipeline reproduce CBraMod's published MentalArithmetic result?

Published (Wang et al., ICLR 2025, Table 12): balanced accuracy 0.7256 +- 0.0132, AUROC 0.7905 +- 0.0073.
Data: PhysioNet eegmat 1.0.0 (Zyma et al. 2019), 36 subjects, rest (_1) vs mental arithmetic (_2).
Preprocessing, split, head, loss, optimiser and model selection follow the official CBraMod code
(preprocessing/preprocessing_stress.py, models/model_for_stress.py, finetune_trainer.py), except that the
backbone comes from OUR loader (src.models.fm_wrappers.load_cbramod), which is what the test checks.

Arms (3 seeds each):
  official   pretrained backbone, official recipe (50 epochs, AdamW, backbone lr 1e-4, head lr 5e-4, wd 5e-2,
             cosine, clip 1, dropout 0.1, best epoch by validation AUROC)
  random     same, random initial weights (the A1 analogue)
  m2recipe   pretrained backbone, our M2-adapt recipe (2 linear-probe epochs, then layer-wise lr decay 0.75,
             tuned lr/wd/dropout from configs/m2_recipe.json, patience 3, at most 10 epochs, best by val AUROC)

    python -m src.posctl_stress prep  data/raw/eegmat     # EDF -> data/cache/eegmat.npz
    python -m src.posctl_stress run                       # all arms x seeds -> reports/posctl_stress.csv/.md
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "data" / "cache" / "eegmat.npz"
OUT = ROOT / "reports"
CH = ['EEG Fp1', 'EEG Fp2', 'EEG F3', 'EEG F4', 'EEG F7', 'EEG F8', 'EEG T3', 'EEG T4', 'EEG C3', 'EEG C4',
      'EEG T5', 'EEG T6', 'EEG P3', 'EEG P4', 'EEG O1', 'EEG O2', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG A2-A1']
SEEDS = (11, 22, 33)
PUBLISHED = {"bal_acc": 0.7256, "bal_acc_sd": 0.0132, "auroc": 0.7905, "auc_pr": 0.6267}
PASS_BAL_ACC = PUBLISHED["bal_acc"] - 0.05   # fixed in D-024 before any run
PASS_AUROC = PUBLISHED["auroc"] - 0.05


def prep(raw_dir: str) -> None:
    import mne
    files = sorted(p.name for p in Path(raw_dir).rglob("Subject*.edf"))
    assert len(files) == 72, len(files)
    split = {"train": files[:56], "val": files[56:64], "test": files[64:]}
    xs, ys, part, subj = [], [], [], []
    paths = {p.name: p for p in Path(raw_dir).rglob("Subject*.edf")}
    for key, names in split.items():
        for f in names:
            raw = mne.io.read_raw_edf(paths[f], preload=True, verbose="error")
            raw.pick(CH)
            raw.reorder_channels(CH)
            raw.resample(200, verbose="error")
            eeg = raw.get_data(units="uV")
            a = eeg.shape[1] % 1000
            if a:
                eeg = eeg[:, :-a]
            eeg = eeg.reshape(20, -1, 5, 200).transpose(1, 0, 2, 3)
            xs.append(eeg.astype(np.float32))
            ys += [int(f[-5]) - 1] * len(eeg)
            part += [key] * len(eeg)
            subj += [f[:9]] * len(eeg)
    x = np.concatenate(xs)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, x=x, y=np.array(ys), part=np.array(part), subj=np.array(subj))
    print("samples", len(x), {k: int((np.array(part) == k).sum()) for k in split})


class Head(nn.Module):  # official 'all_patch_reps' classifier
    def __init__(self, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(20 * 5 * 200, 1000), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(1000, 200), nn.ELU(), nn.Dropout(dropout), nn.Linear(200, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


class Net(nn.Module):
    def __init__(self, pretrained: bool, dropout: float, device: str):
        super().__init__()
        from src.models.fm_wrappers import load_cbramod
        self.backbone = load_cbramod(pretrained=pretrained, device=device)
        self.head = Head(dropout).to(device)

    def forward(self, x):
        return self.head(self.backbone(x))


def metrics(model, x, y, device):
    from sklearn.metrics import auc, balanced_accuracy_score, precision_recall_curve, roc_auc_score
    model.eval()
    s = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            s.append(torch.sigmoid(model(torch.from_numpy(x[i:i + 64]).to(device))).float().cpu().numpy())
    s = np.concatenate(s)
    p, r, _ = precision_recall_curve(y, s, pos_label=1)
    return {"bal_acc": balanced_accuracy_score(y, (s > 0.5).astype(int)), "auroc": roc_auc_score(y, s),
            "auc_pr": auc(r, p)}


def layer_groups(model, lr, decay=0.75):
    layers = list(model.backbone.encoder.layers)
    n = len(layers)
    groups = [{"params": list(l.parameters()), "lr": lr * decay ** (n - i)} for i, l in enumerate(layers)]
    seen = {id(p) for g in groups for p in g["params"]}
    rest = [p for p in model.backbone.parameters() if id(p) not in seen]
    groups.append({"params": rest, "lr": lr * decay ** (n + 1)})
    groups.append({"params": list(model.head.parameters()), "lr": lr})
    return groups


def train_arm(arm: str, seed: int, d: dict, device: str) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    m2 = json.loads((ROOT / "configs" / "m2_recipe.json").read_text())["hyperparameters"]["dtu2020"]
    dropout = m2["dropout"] if arm == "m2recipe" else 0.1
    model = Net(pretrained=(arm != "random"), dropout=dropout, device=device)
    xtr, ytr = d["train"]
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    steps_per_epoch = int(np.ceil(len(xtr) / 64))
    if arm == "m2recipe":
        epochs, patience, lp = 2 + 10, 3, 2
    else:
        epochs, patience, lp = 50, None, 0
        bb = list(model.backbone.parameters())
        opt = torch.optim.AdamW([{"params": bb, "lr": 1e-4},
                                 {"params": list(model.head.parameters()), "lr": 0.001 * (64 / 256) ** 0.5}],
                                weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=1e-6)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(epochs):
        if arm == "m2recipe" and ep in (0, lp):
            stage_ft = ep >= lp
            for p in model.backbone.parameters():
                p.requires_grad = stage_ft
            groups = layer_groups(model, m2["lr"]) if stage_ft else [{"params": list(model.head.parameters()),
                                                                       "lr": m2["lr"]}]
            opt = torch.optim.AdamW(groups, weight_decay=m2["wd"])
            sched = None
        model.train()
        order = rng.permutation(len(xtr))
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            xb = torch.from_numpy(xtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx]).float().to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
        v = metrics(model, *d["val"], device)["auroc"]
        if v > best:
            best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            bad += 1
            if patience and ep >= lp and bad >= patience:
                break
    model.load_state_dict(best_state)
    te = metrics(model, *d["test"], device)
    return {"arm": arm, "seed": seed, "best_epoch": best_ep, "val_auroc": best, **{f"test_{k}": v for k, v in te.items()}}


def run() -> None:
    z = np.load(CACHE)
    x = z["x"] / 100.0  # official: microvolts / 100
    d = {k: (x[z["part"] == k].astype(np.float32), z["y"][z["part"] == k].astype(np.int64))
         for k in ("train", "val", "test")}
    print({k: len(v[1]) for k, v in d.items()})
    device = "cuda"
    rows = []
    out_csv = OUT / "posctl_stress.csv"
    for arm in ("official", "random", "m2recipe"):
        for seed in SEEDS:
            t0 = time.time()
            r = train_arm(arm, seed, d, device)
            r["minutes"] = (time.time() - t0) / 60
            rows.append(r)
            print(r, flush=True)
            import pandas as pd
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df.groupby("arm")[["test_bal_acc", "test_auroc", "test_auc_pr"]].agg(["mean", "std"])
    off = df[df.arm == "official"]
    ok = off.test_bal_acc.mean() >= PASS_BAL_ACC and off.test_auroc.mean() >= PASS_AUROC
    lines = ["# Positive control: CBraMod on MentalArithmetic (D-024)", "",
             f"Published: balanced accuracy {PUBLISHED['bal_acc']} +- {PUBLISHED['bal_acc_sd']}, "
             f"AUROC {PUBLISHED['auroc']}, AUC-PR {PUBLISHED['auc_pr']}.",
             f"Pass rule (fixed before running): official-arm mean balanced accuracy >= {PASS_BAL_ACC:.4f} "
             f"and mean AUROC >= {PASS_AUROC:.4f}.", "", g.round(4).to_string(), "",
             f"Verdict: {'PASS' if ok else 'FAIL'}", "", df.round(4).to_string(index=False)]
    (OUT / "posctl_stress.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"prep": lambda: prep(sys.argv[2]), "run": run}[sys.argv[1]]()
