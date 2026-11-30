"""Reads a background job's PDF page by page: python -I ocr_worker.py <job dir>.

A process of its own (started by ingest_jobs at low priority) so a 20-minute
OCR run never competes with the API's event loop. Each page is appended to
pages.jsonl as soon as it is read; started again on the same folder it skips
the pages already there, so a restart costs at most the pages in flight.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":                  # -I drops the script's folder from sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

PAGES = "pages.jsonl"
UPLOAD = "upload.pdf"
PID = "worker.pid"


def read_pages(job_dir: Path) -> dict[int, str]:
    """Saved pages by index. A line cut short by a kill is ignored."""
    pages: dict[int, str] = {}
    try:
        lines = (job_dir / PAGES).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return pages
    for line in lines:
        try:
            row = json.loads(line)
            pages[int(row["i"])] = str(row["text"])
        except (ValueError, KeyError, TypeError):
            continue
    return pages


def _rewrite_clean(job_dir: Path, pages: dict[int, str]) -> None:
    """Drop a torn last line, so new pages never get glued onto it."""
    path = job_dir / PAGES
    if not path.exists() or path.read_bytes().endswith(b"\n") or not path.stat().st_size:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps({"i": i, "text": t}) + "\n" for i, t in sorted(pages.items())),
                   encoding="utf-8")
    os.replace(tmp, path)


def run(job_dir: Path) -> int:
    """Read every page not yet saved; returns how many were read now."""
    import extract

    done = read_pages(job_dir)
    _rewrite_clean(job_dir, done)
    raw = (job_dir / UPLOAD).read_bytes()
    count = 0
    with open(job_dir / PAGES, "a", encoding="utf-8") as out:
        for i, text in extract.iter_pdf_pages(raw, skip=frozenset(done)):
            out.write(json.dumps({"i": i, "text": text}) + "\n")
            out.flush()
            count += 1
    return count


def main() -> int:
    job_dir = Path(sys.argv[1])
    (job_dir / PID).write_text(str(os.getpid()))
    try:
        run(job_dir)
    except Exception as e:                  # the reason goes back to the job
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
