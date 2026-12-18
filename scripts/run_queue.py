"""Run a queue of training runs in one process, in order. Each line of the queue file holds the
arguments of one src.train run (blank lines and lines starting with # are ignored). Finished runs
(summary JSON present) are skipped, so a stopped queue resumes at the first unfinished run.
A failed run is logged and the queue continues.

    python scripts/run_queue.py configs/queues/smoke.txt
"""
from __future__ import annotations

import os
import shlex
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train  # noqa: E402


def main(path: str) -> None:
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    failed = []
    for k, line in enumerate(lines, 1):
        print(f"--- [{k}/{len(lines)}] {line}", flush=True)
        try:
            train.run(train.parse(shlex.split(line)))
        except Exception:
            traceback.print_exc()
            failed.append(line)
            print(f"Run failed: {line}", flush=True)
    print(f"queue finished: {len(lines) - len(failed)} ok, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
