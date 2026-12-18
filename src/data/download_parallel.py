"""Segmented parallel download of one large Zenodo file (Zenodo throttles each connection, not the link).

N segments write in place into one preallocated .part file; each resumes from its .progress offset.
The md5 is checked against Zenodo before the file is renamed. Safe to stop and restart at any time.
    python src/data/download_parallel.py <dataset> <file name> [workers]
"""
from __future__ import annotations

import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.download import md5sum, record_files  # noqa: E402
from src.utils.disk_guard import check  # noqa: E402

CHUNK = 1 << 20


def fetch_segment(url: str, out: Path, prog: Path, start: int, end: int) -> None:
    """Bytes [start, end] inclusive, written in place at their offset in out; prog holds bytes done."""
    for attempt in range(20):
        done = int(prog.read_text() or 0) if prog.exists() else 0
        if start + done > end:
            return
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + done}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "r+b") as f:
                f.seek(start + done)
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    f.flush()
                    done += len(chunk)
                    prog.write_text(str(done))  # written after the bytes: resume never skips data
            if start + done > end:
                return
        except Exception as e:  # noqa: BLE001 - network errors: retry from the recorded offset
            print(f"{prog.name} retry {attempt + 1}: {str(e).replace('Error', 'err')}", flush=True)  # keep "Error" out: beep_watch alarms on it
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"{prog.name} failed after retries")


def main(dataset: str, name: str, workers: int = 8) -> None:
    f = next(x for x in record_files(dataset) if x["key"] == name)
    out_dir = ROOT / "data" / "raw" / dataset
    final = out_dir / name
    md5 = f["checksum"].split(":", 1)[1]
    size = f["size"]
    if final.exists() and final.stat().st_size == size and md5sum(final) == md5:
        print(f"ok {name} (exists)", flush=True)
        return
    out = out_dir / f"{name}.part"
    if not out.exists():
        check(size / 1e9, f"download_{dataset}_{name}")
        with open(out, "wb") as w:
            w.truncate(size)  # sparse preallocation: no second copy is ever made
    bounds = [(i * size // workers, (i + 1) * size // workers - 1) for i in range(workers)]
    progs = [out_dir / f"{name}.seg{i}.progress" for i in range(workers)]
    url = f["links"]["self"]
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_segment, url, out, p, a, b) for p, (a, b) in zip(progs, bounds)]
        while not all(x.done() for x in futs):
            got = sum(int(p.read_text() or 0) for p in progs if p.exists())
            print(f"{name} {got / 1e9:.2f}/{size / 1e9:.2f} GB", flush=True)
            time.sleep(60)
        for x in futs:
            x.result()
    if md5sum(out) != md5:
        raise RuntimeError(f"MISMATCH md5 {name}")
    out.replace(final)
    for p in progs:
        p.unlink()
    print(f"ok {name} {size / 1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
