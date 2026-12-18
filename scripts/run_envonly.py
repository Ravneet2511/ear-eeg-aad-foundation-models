"""KC5 envelope-only control on the G1 content-disjoint validation cell: B2 and M2-adapt ft with the EEG
replaced by noise, DTU 2020 E-in, 5 folds. Chance (0.5) is expected; accuracy near the EEG models' 0.68
would mean the stimulus envelopes alone carry the label. Resumable (skips finished runs)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [(["--model", "b2"], "b2_for_dtu2020"),
          (["--model", "m2adapt", "--recipe", "ft"], "m2aft_for_dtu2020_p1")]
for fold in range(5):
    for args, cfg in MODELS:
        c = json.loads((ROOT / "configs" / "tuned" / f"{cfg}.json").read_text())
        cmd = [sys.executable, "-X", "utf8", "-u", "src/train.py", *args, "--ds", "dtu2020", "--setup", "E-in",
               "--fold", str(fold), "--block", "G1B", "--score-val-b", "--eeg-null", "--no-save",
               "--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]
        print(f"=== envonly {args[1]} {args[-1]} fold {fold}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode:
            print("FAILED", flush=True)
