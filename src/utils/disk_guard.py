"""Storage guard for the 100 GB project cap (PROTOCOL.md).

Run at the start of every download, preprocessing and training script:

    from src.utils.disk_guard import check
    check(next_step_gb=12.0, step="download_earsaad")

If the project lives on its own 100 GB volume (the planned VHDX), usage is
the volume's used space. Otherwise usage is the size of the project folder,
summed over files, so the cap is still enforced.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAP_GB = 100.0
ABORT_GB = 90.0
PROJECTED_ABORT_GB = 95.0
LEDGER = ROOT / "reports" / "disk_ledger.csv"


class StorageCapError(RuntimeError):
    pass


def _folder_gb(path: Path) -> float:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total / 1e9


def usage_gb() -> tuple[float, str]:
    """Return (used GB, method). Uses volume usage only if the volume is a dedicated <=110 GB disk."""
    du = shutil.disk_usage(ROOT)
    if du.total / 1e9 <= 110:
        return du.used / 1e9, "volume"
    extra = os.environ.get("EEGAAD_EXTRA_DIRS", "")  # e.g. conda env path outside the repo
    gb = _folder_gb(ROOT) + sum(_folder_gb(Path(p)) for p in extra.split(os.pathsep) if p)
    return gb, "folder"


def check(next_step_gb: float = 0.0, step: str = "unspecified") -> float:
    used, method = usage_gb()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "step", "method", "used_gb", "next_step_gb"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), step, method,
                    f"{used:.2f}", f"{next_step_gb:.2f}"])
    if used > ABORT_GB:
        raise StorageCapError(f"{step}: usage {used:.1f} GB > {ABORT_GB} GB abort level")
    if used + next_step_gb > PROJECTED_ABORT_GB:
        raise StorageCapError(
            f"{step}: usage {used:.1f} GB + next step {next_step_gb:.1f} GB > {PROJECTED_ABORT_GB} GB")
    return used


if __name__ == "__main__":
    step_gb = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    print(f"used {check(step_gb, 'manual'):.2f} GB (cap {CAP_GB} GB)")
