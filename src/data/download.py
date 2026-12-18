"""Resumable download of individual Zenodo files with md5 verification (PROTOCOL.md).

Usage:
    python -m src.data.download avgc            # all files of one dataset
    python -m src.data.download kul S1.mat S2.mat

Full archives are never stored: Ear-SAAD uses src/data/httpzip.py (selective
member extraction) and DTU 2020 uses a streamed, filtered tar extraction.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.utils.disk_guard import ROOT, check

RECORDS = {  # dataset -> Zenodo record id of the version actually used
    "earsaad": "16536441",
    "dtu2020": "3618205",
    "avgc": "11058711",
    "kul": "21415059",  # v2.1 (concept 3377910)
    "dtu2018": "1199011",
}
SKIP = {  # files never downloaded
    "earsaad": {"preprocessedData.zip", "bids_dataset.zip"},
    "dtu2020": {"ds-eeg-snhl.tar"},
    "dtu2018": {"EEG.zip"},  # raw 16 GB: fetched only by name, for the EOG channels (preproc release has EOG regressed out)
}


def record_files(dataset: str) -> list[dict]:
    for attempt in range(8):  # Zenodo API answers 429 when busy: back off and retry
        try:
            with urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORDS[dataset]}") as r:
                return json.load(r)["files"]
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 7:
                raise
            time.sleep(15 * (attempt + 1))


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dataset: str, f: dict, out_dir: Path) -> Path:
    dst = out_dir / f["key"]
    want = f["checksum"].split(":", 1)[1]
    if dst.exists() and dst.stat().st_size == f["size"] and md5sum(dst) == want:
        return dst
    check(f["size"] / 1e9, f"download_{dataset}_{f['key']}")
    url = f["links"]["self"]
    for attempt in range(6):
        have = dst.stat().st_size if dst.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, dst.open("ab" if have else "wb") as fh:
                for chunk in iter(lambda: r.read(1 << 22), b""):
                    fh.write(chunk)
            break
        except Exception as exc:  # resume on network error
            print(f"  retry {attempt + 1} for {f['key']}: {exc}")
            time.sleep(2 ** attempt)
    got = md5sum(dst)
    if got != want:
        dst.unlink()
        raise RuntimeError(f"md5 mismatch for {f['key']}: {got} != {want}")
    return dst


def main(dataset: str, names: list[str]) -> None:
    out_dir = ROOT / "data" / "raw" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = out_dir / "CHECKSUMS.md5"
    for f in record_files(dataset):
        if (names and f["key"] not in names) or (not names and f["key"] in SKIP.get(dataset, set())):
            continue
        p = fetch(dataset, f, out_dir)
        line = f"{f['checksum'].split(':', 1)[1]}  {p.name}\n"
        if not ledger.exists() or line not in ledger.read_text():
            with ledger.open("a") as fh:
                fh.write(line)
        print(f"ok {p.name} {f['size'] / 1e9:.3f} GB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
