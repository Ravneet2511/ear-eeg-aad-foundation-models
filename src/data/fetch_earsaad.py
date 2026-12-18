"""Ear-SAAD: extract the needed BIDS members over HTTP range requests, several in parallel.

The 12.2 GB archive is never stored; preprocessedData.zip is never downloaded.
Member CRC-32 values from the zip directory are verified for every extracted file.
"""
from __future__ import annotations

import sys
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.httpzip import open_remote_zip  # noqa: E402
from src.utils.disk_guard import check  # noqa: E402

URL = "https://zenodo.org/api/records/16536441/files/bids_dataset.zip/content"
OUT = ROOT / "data" / "raw" / "earsaad"
KEEP = (".set", ".fdt", ".tsv", ".json", ".wav", "README")


def extract(info) -> str:
    dst = OUT / info.filename
    if dst.exists() and dst.stat().st_size == info.file_size:
        return f"skip {info.filename}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    z = open_remote_zip(URL, buffer_size=8 << 20)  # one connection per worker
    crc = 0
    tmp = dst.with_suffix(dst.suffix + ".part")
    with z.open(info) as src, tmp.open("wb") as fh:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            fh.write(chunk)
            crc = zlib.crc32(chunk, crc)
    if crc != info.CRC:
        tmp.unlink()
        raise RuntimeError(f"CRC mismatch {info.filename}")
    tmp.replace(dst)
    return f"ok {info.filename} {info.file_size / 1e9:.2f} GB"


def main(workers: int = 6) -> None:
    infos = [i for i in open_remote_zip(URL).infolist()
             if not i.is_dir() and i.filename.endswith(KEEP)]
    check(sum(i.file_size for i in infos) / 1e9, "download_earsaad")
    infos.sort(key=lambda i: -i.file_size)  # big .fdt files first
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(extract, i) for i in infos]
        for f in as_completed(futs):
            print(f.result(), flush=True)
    print("done", len(infos), "members", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
