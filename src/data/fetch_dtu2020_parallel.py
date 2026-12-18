"""DTU 2020: index the remote tar, then fetch only AAD-relevant members in parallel (no archive stored)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.tar_index import fetch_many, index_tar  # noqa: E402
from src.utils.disk_guard import check  # noqa: E402

URL = "https://zenodo.org/api/records/3618205/files/ds-eeg-snhl.tar/content"
NON_AAD = re.compile(r"task-(rest|tonestimuli)_eeg\.bdf$", re.I)

rows = index_tar(URL, ROOT / "data" / "inventory" / "dtu2020_tar_index.tsv")
files = [r for r in rows if r["type"] in ("0", "\0")]
keep = [r for r in files if not NON_AAD.search(r["name"])]
big_other = [r for r in keep if r["size"] > 50e6 and "selectiveattention" not in r["name"]]
print(f"{len(files)} files {sum(r['size'] for r in files)/1e9:.1f} GB; keeping {len(keep)} "
      f"{sum(r['size'] for r in keep)/1e9:.1f} GB", flush=True)
for r in big_other:
    print("  large non-SA kept:", r["name"], round(r["size"] / 1e6), "MB", flush=True)
check(sum(r["size"] for r in keep) / 1e9, "download_dtu2020")
keep.sort(key=lambda r: -r["size"])
fetch_many(URL, keep, ROOT / "data" / "raw" / "dtu2020", workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
print("done", flush=True)
