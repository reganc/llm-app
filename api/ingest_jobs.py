"""Background jobs for big uploads: scanned PDFs that Tesseract reads.

The Practical Home Physician (1,214 scanned pages) needs 22 min of OCR. As a
normal upload it held the request open and was cut off 12 min in when the
API was restarted. An upload with `ocr_job_pages` or more scanned pages
(extract.needs_background) now becomes a job: the route saves the file and
returns 202 at once, and this module reads it in a separate low-priority
process (ocr_worker), one job at a time, oldest first.

Each job is a folder in DATA_DIR/ingest_jobs: job.json (status), upload.pdf
(0600, deleted when the job ends) and pages.jsonl (pages read so far). A job
running when the API stops is queued again on startup and resumes from its
saved pages; one that gets no further in MAX_STALLS starts is failed. When
the pages are read, a "library" job stores the book like a Library upload;
a "chat" job also opens the chat, like a chat upload.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import memory as mem
import ocr_worker
from config import CFG, DATA_DIR
from extract import join_pages

log = logging.getLogger("llm-api.ingest_jobs")

JOBS_DIR = DATA_DIR / "ingest_jobs"
ACTIVE = ("queued", "running")
MAX_STALLS = 3            # starts in a row with no new page before giving up
KEEP_FINISHED = 30        # finished jobs whose status stays listed
_POLL_S = 2.0             # how often progress is read while a worker runs

_wake = asyncio.Event()
_current: dict = {}       # {"id": job id, "proc": worker process} while one runs


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _save(job: dict) -> dict:
    path = _dir(job["id"]) / "job.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return job


def get(job_id: str) -> dict | None:
    if not job_id or "/" in job_id or job_id.startswith("."):
        return None
    try:
        return json.loads((_dir(job_id) / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _all() -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    jobs = [j for j in (get(p.name) for p in JOBS_DIR.iterdir() if p.is_dir()) if j]
    return sorted(jobs, key=lambda j: j["seq"])


def list_jobs(limit: int = 20) -> list[dict]:
    """Newest first."""
    return list(reversed(_all()))[:limit]


def public(job: dict) -> dict:
    """What the API shows: no paths, no text."""
    keys = ("id", "filename", "kind", "status", "pages_total", "pages_done",
            "created_at", "finished_at", "error", "result")
    return {k: job.get(k) for k in keys}


def create(raw: bytes, *, filename: str, kind: str, options: dict) -> dict:
    """Save the upload and queue it. `kind` is "library" (store the book with
    options title/source_type/identifier) or "chat" (also open a chat, with
    options conversation_name/system_prompt_key)."""
    from extract import scanned_pages

    if kind not in ("library", "chat"):
        raise ValueError(f"unknown job kind {kind!r}")
    job_id = uuid.uuid4().hex[:12]
    job_dir = _dir(job_id)
    job_dir.mkdir(parents=True)
    fd = os.open(job_dir / ocr_worker.UPLOAD, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    job = {
        "id": job_id, "seq": time.time_ns(), "filename": filename, "kind": kind,
        "options": options, "status": "queued", "pages_total": scanned_pages(raw)[0],
        "pages_done": 0, "pages_at_start": 0, "stalls": 0, "attempts": 0,
        "created_at": _now(), "finished_at": None, "error": None, "result": None,
    }
    _save(job)
    log.info("ingest job %s queued: %d pages (%s)", job_id, job["pages_total"], kind)
    return job


async def submit(raw: bytes, *, filename: str, kind: str, options: dict) -> dict:
    """`create` off the event loop (a book is tens of MB), then wake the runner."""
    job = await asyncio.to_thread(create, raw, filename=filename, kind=kind, options=options)
    _wake.set()
    return job


def _finish(job: dict, status: str, *, error: str | None = None,
            result: dict | None = None) -> dict:
    job = _save({**job, "status": status, "error": error, "result": result,
                 "finished_at": _now()})
    for name in (ocr_worker.UPLOAD, ocr_worker.PAGES, ocr_worker.PID, "worker.err"):
        try:
            (_dir(job["id"]) / name).unlink()
        except FileNotFoundError:
            pass
    _prune()
    return job


def _prune() -> None:
    finished = [j for j in _all() if j["status"] not in ACTIVE]
    for job in finished[:-KEEP_FINISHED] if len(finished) > KEEP_FINISHED else []:
        shutil.rmtree(_dir(job["id"]), ignore_errors=True)


def cancel(job_id: str) -> dict | None:
    job = get(job_id)
    if not job:
        return None
    if job["status"] not in ACTIVE:
        return job
    if _current.get("id") == job_id and _current.get("proc"):
        _current["cancelled"] = True
        _current["proc"].terminate()
    return _finish(job, "cancelled")


def recover() -> None:
    """On startup: a job left running was interrupted by a restart. Queue it
    again to resume from its saved pages, unless it got no further on its
    last MAX_STALLS starts."""
    for job in _all():
        if job["status"] != "running":
            continue
        done = len(ocr_worker.read_pages(_dir(job["id"])))
        stalls = job.get("stalls", 0) + 1 if done <= job.get("pages_at_start", 0) else 0
        if stalls >= MAX_STALLS:
            _finish(job, "failed", error=f"stopped: the API restarted {stalls} times "
                                         f"without another page read ({done} of {job['pages_total']})")
            continue
        _save({**job, "status": "queued", "pages_done": done, "stalls": stalls})
        log.info("ingest job %s resumes at page %d of %d", job["id"], done, job["pages_total"])


def _kill_orphan(job_dir: Path) -> None:
    """A worker left from a process that stopped without stopping it (a code
    reload) would write the same pages file."""
    try:
        pid = int((job_dir / ocr_worker.PID).read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return
    if b"ocr_worker.py" in cmd:
        os.kill(pid, signal.SIGTERM)


async def _read_pages(job_dir: Path, on_progress) -> tuple[int, str]:
    """Run the worker on `job_dir`; (exit code, end of its stderr)."""
    _kill_orphan(job_dir)
    # stderr to a file: a pipe read only at the end fills up and stalls the
    # worker if Tesseract warns about many pages.
    err_path = job_dir / "worker.err"
    with open(err_path, "wb") as err_file:
        proc = await asyncio.create_subprocess_exec(
            "nice", "-n", "10", sys.executable, "-I",
            str(Path(ocr_worker.__file__).resolve()), str(job_dir),
            stdout=asyncio.subprocess.DEVNULL, stderr=err_file)
    _current["proc"] = proc
    try:
        while True:
            try:
                await asyncio.wait_for(asyncio.shield(proc.wait()), _POLL_S)
                break
            except asyncio.TimeoutError:
                on_progress(len(ocr_worker.read_pages(job_dir)))
        err = err_path.read_bytes()[-2000:].decode("utf-8", errors="replace")
        return proc.returncode, err.strip()[-300:]
    finally:
        if proc.returncode is None:          # the API is stopping: stop the worker too
            proc.terminate()


async def _deliver(job: dict, text: str) -> dict:
    """Store the book; for a chat job also open the chat. Result for the job."""
    opts = job["options"]
    if job["kind"] == "library":
        res = await mem.store_knowledge(text=text, title=opts["title"],
                                        source_type=opts["source_type"],
                                        identifier=opts["identifier"])
        if res.get("error"):
            raise RuntimeError(res["error"])
        return {"source_id": res.get("source_id"), "chunks_stored": res.get("chunks_stored")}
    # A chat job: the same chat a normal chat upload opens.
    from ingest import open_document_chat

    conv = open_document_chat(text, filename=job["filename"], source_type="pdf",
                              conversation_name=opts.get("conversation_name", ""),
                              system_prompt_key=opts.get("system_prompt_key", "default"))
    result = {"conversation_id": conv["id"], "name": conv["name"]}
    if CFG.memory_enabled and mem.is_available():
        res = await mem.store_knowledge(text=text, title=job["filename"], source_type="pdf",
                                        identifier=job["filename"])
        if res.get("error"):
            log.warning("ingest job %s: chat opened, library store failed: %s",
                        job["id"], res["error"])
        result["chunks_stored"] = res.get("chunks_stored", 0)
    return result


async def _run(job: dict) -> None:
    job_dir = _dir(job["id"])
    start = len(ocr_worker.read_pages(job_dir))
    job = _save({**job, "status": "running", "attempts": job["attempts"] + 1,
                 "pages_done": start, "pages_at_start": start})
    _current.clear()
    _current["id"] = job["id"]

    def progress(done: int) -> None:
        nonlocal job
        if done != job["pages_done"] and get(job["id"]).get("status") == "running":
            job = _save({**job, "pages_done": done})

    try:
        code, err = await _read_pages(job_dir, progress)
    finally:
        cancelled = _current.pop("cancelled", False)
        _current.clear()
    if cancelled or get(job["id"])["status"] != "running":
        return
    if code != 0:
        _finish(job, "failed", error=f"reading the pages failed: {err or f'exit {code}'}")
        return
    pages = ocr_worker.read_pages(job_dir)
    job = _save({**job, "pages_done": len(pages)})
    text = join_pages(t for _, t in sorted(pages.items()))
    if not text:
        _finish(job, "failed", error="no text could be read from this PDF, even with OCR")
        return
    try:
        result = await _deliver(job, text)
    except Exception as e:
        log.warning("ingest job %s: storing failed: %s", job["id"], e)
        _finish(job, "failed", error=f"storing failed: {e}")
        return
    _finish(job, "done", result=result)
    log.info("ingest job %s done: %d pages", job["id"], len(pages))


async def run_pending() -> None:
    """Run queued jobs, oldest first, until none are left."""
    while True:
        queued = [j for j in _all() if j["status"] == "queued"]
        if not queued:
            return
        await _run(queued[0])


async def loop() -> None:
    """Lifespan task: resume interrupted jobs, then run each new one."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    recover()
    while True:
        _wake.clear()
        try:
            await run_pending()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("ingest jobs: runner error")
        await _wake.wait()
