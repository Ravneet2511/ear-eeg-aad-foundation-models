"""P3 EOG-only model: B2 architecture on the 4 AV-GC-AAD EOG channels (PROTOCOL.md section 5), main recipe
(shifted negatives, DTU 2020 tuned settings), seeds 11 and 22, 5 listener folds. Scored on the same test
listeners and windows as the EEG models; P3 analysis splits by condition. End marker reports/runs/P3EOG_DONE.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
c = json.loads((ROOT / "configs" / "tuned" / "b2_for_dtu2020.json").read_text())
for seed in (11, 22):
    for fold in range(5):
        cmd = [sys.executable, "-X", "utf8", "-u", "src/train.py", "--model", "b2", "--ds", "avgc", "--setup", "EOG",
               "--fold", str(fold), "--seed", str(seed), "--block", "MAIN", "--neg", "shifted",
               "--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]
        print(f"=== EOG-only fold {fold} seed {seed}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode:
            print("FAILED", flush=True)
(ROOT / "reports" / "runs" / "P3EOG_DONE").write_text("done\n")
print("P3 EOG runs finished", flush=True)
