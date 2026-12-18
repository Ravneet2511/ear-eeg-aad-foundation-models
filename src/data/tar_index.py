"""Index a remote (uncompressed) tar by walking its 512-byte headers with HTTP range requests,
then fetch chosen members in parallel by byte range. The archive is never stored.

Handles ustar, GNU long names ('L') and pax headers ('x', 'g').
"""
from __future__ import annotations

import csv
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def get_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(40):  # Zenodo throttles with 429: back off longer instead of failing the job
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(30 + 15 * min(attempt, 6))
                continue
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"range {start}-{end} failed")


def _num(field: bytes) -> int:
    if field[0] & 0x80:  # base-256 for large sizes
        return int.from_bytes(field[1:], "big")
    s = field.replace(b"\0", b"").strip()
    return int(s, 8) if s else 0


def _pad(n: int) -> int:
    return (n + 511) // 512 * 512


def index_tar(url: str, out_tsv: Path) -> list[dict]:
    """Return list of {name, offset (data start), size}. Resumes from an existing TSV."""
    rows: list[dict] = []
    pos = 0
    if out_tsv.exists():
        with out_tsv.open() as fh:
            rows = [dict(r, offset=int(r["offset"]), size=int(r["size"])) for r in csv.DictReader(fh, delimiter="\t")]
        if rows:
            pos = rows[-1]["offset"] + _pad(rows[-1]["size"])
    fh = out_tsv.open("a", newline="")
    w = csv.writer(fh, delimiter="\t")
    if not rows:
        w.writerow(["name", "offset", "size", "type"])
    longname = None
    pax_path = None
    while True:
        hdr = get_range(url, pos, pos + 511)
        if hdr == b"\0" * 512:
            break
        name = hdr[0:100].split(b"\0", 1)[0].decode("utf8", "replace")
        prefix = hdr[345:500].split(b"\0", 1)[0].decode("utf8", "replace")
        if prefix:
            name = prefix + "/" + name
        size = _num(hdr[124:136])
        typ = chr(hdr[156]) if hdr[156] else "0"
        data_start = pos + 512
        if typ == "L":
            longname = get_range(url, data_start, data_start + size - 1).split(b"\0", 1)[0].decode("utf8")
        elif typ in "xg":
            body = get_range(url, data_start, data_start + size - 1).decode("utf8", "replace")
            for line in body.splitlines():
                if " path=" in line:
                    pax_path = line.split(" path=", 1)[1]
        else:
            real = pax_path or longname or name
            longname = pax_path = None
            w.writerow([real, data_start, size, typ])
            fh.flush()
            rows.append({"name": real, "offset": data_start, "size": size, "type": typ})
        pos = data_start + _pad(size)
    fh.close()
    return rows


def fetch_member(url: str, row: dict, out_dir: Path, chunk: int = 32 << 20) -> str:
    dst = out_dir / row["name"]
    if dst.exists() and dst.stat().st_size == row["size"]:
        return f"skip {row['name']}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0  # resume after stop/restart
    have -= have % chunk  # keep only whole chunks (a partial last chunk may be cut)
    with tmp.open("r+b" if tmp.exists() else "wb") as fh:
        fh.truncate(have)
        fh.seek(have)
        start, end = row["offset"], row["offset"] + row["size"] - 1
        for s in range(start + have, end + 1, chunk):
            if row["size"]:
                fh.write(get_range(url, s, min(s + chunk - 1, end)))
    if tmp.stat().st_size != row["size"]:
        raise RuntimeError(f"size mismatch {row['name']}")
    tmp.replace(dst)
    return f"ok {row['name']} {row['size'] / 1e6:.0f} MB"


def fetch_many(url: str, rows: list[dict], out_dir: Path, workers: int = 8) -> None:
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(fetch_member, url, r, out_dir) for r in rows]):
            print(f.result(), flush=True)


if __name__ == "__main__":
    url, out = sys.argv[1], Path(sys.argv[2])
    rows = index_tar(url, out)
    print(len(rows), "members;", round(sum(r["size"] for r in rows) / 1e9, 2), "GB")
