"""DTU 2020 (ds-eeg-snhl.tar): stream the 34.9 GB tar once, keep only AAD-relevant members.

Kept: every member < 50 MB (metadata, events, channels, envelopes, stimuli lists), and large
files whose path names the selective-attention task. Skipped large files (resting state,
tone ERP, EFR, ...) are listed in data/inventory/dtu2020_tar_listing.tsv so a later re-stream
can fetch them if a loader needs them. The md5 of the whole stream is checked against Zenodo.
"""
from __future__ import annotations

import hashlib
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.disk_guard import check  # noqa: E402

URL = "https://zenodo.org/api/records/3618205/files/ds-eeg-snhl.tar/content"
MD5 = "41d02a9f0289110a847eee99ccff7612"
OUT = ROOT / "data" / "raw" / "dtu2020"
LISTING = ROOT / "data" / "inventory" / "dtu2020_tar_listing.tsv"
SMALL = 50e6
AAD = re.compile(r"selective|attention|aad|task-?sa\b|_sa_", re.I)
# Large files are skipped only when they clearly belong to a non-AAD recording; unknown names are kept.
NON_AAD = re.compile(r"rest|tone|erp|efr|ffr|ssr|abr|mmn|oddball|click", re.I)


class HashingReader:
    def __init__(self, raw):
        self.raw, self.md5, self.n, self.t0 = raw, hashlib.md5(), 0, time.time()

    def read(self, n=-1):
        b = self.raw.read(n)
        self.md5.update(b)
        self.n += len(b)
        if self.n // (1 << 30) != (self.n - len(b)) // (1 << 30):
            mbps = self.n / 1e6 / (time.time() - self.t0)
            print(f"  streamed {self.n / 1e9:.1f} GB at {mbps:.1f} MB/s", flush=True)
        return b


def main() -> None:
    check(20.0, "download_dtu2020")
    OUT.mkdir(parents=True, exist_ok=True)
    LISTING.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=300) as r, LISTING.open("w") as lst:
        lst.write("name\tsize_bytes\tkept\n")
        hr = HashingReader(r)
        with tarfile.open(fileobj=hr, mode="r|") as tf:
            for m in tf:
                keep = m.isfile() and (m.size < SMALL or bool(AAD.search(m.name))
                                       or not NON_AAD.search(m.name))
                lst.write(f"{m.name}\t{m.size}\t{int(keep)}\n")
                lst.flush()
                if keep:
                    tf.extract(m, OUT, filter="data")
                    if m.size >= SMALL:
                        print(f"kept {m.name} {m.size / 1e6:.0f} MB", flush=True)
        while hr.read(1 << 22):  # drain trailing padding for the md5
            pass
    got = hr.md5.hexdigest()
    print("md5", "OK" if got == MD5 else f"MISMATCH {got}", flush=True)


if __name__ == "__main__":
    main()
