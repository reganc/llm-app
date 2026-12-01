"""Big uploads run as a background job.

The Practical Home Physician (1,214 scanned pages) needs 22 min of OCR; its
upload held the request open and was cut off 12 min in when the API was
restarted. Scans with `ocr_job_pages` or more pages now return 202 at once;
a separate process reads the pages, each saved as it comes, so a restart
resumes from the last page instead of starting over. Tesseract and the
worker process are stubbed; nothing here needs a database or Ollama.
"""
from __future__ import annotations

import asyncio
import dataclasses
import io
import json

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import conversations as conv_store
import extract
import ingest_jobs
import ocr_worker


def _scan_pdf(pages: int, *, words: str = "scan") -> bytes:
    doc = pymupdf.open()
    src = pymupdf.open()
    sp = src.new_page(width=200, height=260)
    sp.insert_text((20, 60), words, fontsize=12)
    pix = sp.get_pixmap(dpi=40, colorspace=pymupdf.csGRAY)
    for _ in range(pages):
        doc.new_page(width=200, height=260).insert_image(pymupdf.Rect(0, 0, 200, 260), pixmap=pix)
    return doc.tobytes()


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    """Fresh job folder; Tesseract answers "text of page N"; the worker
    process runs in-process; memory storage is recorded."""
    monkeypatch.setattr(ingest_jobs, "JOBS_DIR", tmp_path / "ingest_jobs")
    monkeypatch.setattr(extract, "_ocr_available", lambda: True)
    counter = {"n": 0}

    def fake_tesseract(png: bytes) -> str:
        counter["n"] += 1
        return f"text of call {counter['n']}"

    monkeypatch.setattr(extract, "_tesseract", fake_tesseract)

    async def in_process(job_dir, on_progress):
        ocr_worker.run(job_dir)
        return 0, ""

    monkeypatch.setattr(ingest_jobs, "_read_pages", in_process)
    stored: list[dict] = []

    async def store(**kw):
        stored.append(kw)
        return {"source_id": "sid", "chunks_stored": 3, "chars_total": len(kw["text"])}

    monkeypatch.setattr(ingest_jobs.mem, "store_knowledge", store)
    monkeypatch.setattr(ingest_jobs.mem, "is_available", lambda: True)
    return stored


def _run_all():
    asyncio.run(ingest_jobs.run_pending())


# ── which uploads become jobs ────────────────────────────────────────────────

def test_only_scans_with_enough_pages_become_jobs(monkeypatch):
    monkeypatch.setattr(extract, "_ocr_available", lambda: True)
    monkeypatch.setattr(extract, "CFG", dataclasses.replace(extract.CFG, ocr_job_pages=3))
    assert extract.needs_background(_scan_pdf(3))
    assert not extract.needs_background(_scan_pdf(2))
    typed = pymupdf.open()
    for _ in range(5):
        typed.new_page().insert_text((72, 72), "typed", fontsize=11)
    assert not extract.needs_background(typed.tobytes())
    assert not extract.needs_background(b"not a pdf")


def test_without_tesseract_nothing_becomes_a_job(monkeypatch):
    monkeypatch.setattr(extract, "_ocr_available", lambda: False)
    assert not extract.needs_background(_scan_pdf(50))


# ── the worker ───────────────────────────────────────────────────────────────

def test_worker_saves_each_page_and_resumes_after_a_cut(jobs, tmp_path):
    job_dir = tmp_path / "w"
    job_dir.mkdir()
    (job_dir / "upload.pdf").write_bytes(_scan_pdf(4))
    # A previous run saved pages 0 and 2, and was killed mid-way through a line.
    (job_dir / "pages.jsonl").write_text(
        json.dumps({"i": 0, "text": "zero"}) + "\n"
        + json.dumps({"i": 2, "text": "two"}) + "\n" + '{"i": 3, "te')
    assert ocr_worker.run(job_dir) == 2                 # only pages 1 and 3 read
    pages = ocr_worker.read_pages(job_dir)
    assert sorted(pages) == [0, 1, 2, 3]
    assert pages[0] == "zero" and pages[2] == "two"
    for line in (job_dir / "pages.jsonl").read_text().splitlines():
        json.loads(line)                                # no torn line left behind


# ── jobs from start to finish ────────────────────────────────────────────────

def test_a_library_job_stores_the_book_and_cleans_up(jobs):
    job = ingest_jobs.create(_scan_pdf(3), filename="book.pdf", kind="library",
                             options={"title": "Book", "source_type": "document",
                                      "identifier": "book.pdf"})
    assert job["status"] == "queued" and job["pages_total"] == 3
    _run_all()
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "done" and done["pages_done"] == 3
    assert done["result"]["source_id"] == "sid"
    assert jobs[0]["title"] == "Book" and jobs[0]["source_type"] == "document"
    assert jobs[0]["identifier"] == "book.pdf"
    assert jobs[0]["text"] == "text of call 1\n\ntext of call 2\n\ntext of call 3"
    left = {p.name for p in (ingest_jobs.JOBS_DIR / job["id"]).iterdir()}
    assert left == {"job.json"}                         # the upload is not kept


def test_a_job_keeps_a_compound_split_across_lines(jobs, monkeypatch):
    """The book is put together from saved pages, so line-end hyphens are
    decided over the whole book, as for a normal upload."""
    answers = iter(["The earth-element is hard.", "Of the earth-\nelement. A medita-\ntion."])
    monkeypatch.setattr(extract, "_tesseract", lambda png: next(answers))
    ingest_jobs.create(_scan_pdf(2), filename="b.pdf", kind="library",
                       options={"title": "B", "source_type": "document", "identifier": "b.pdf"})
    _run_all()
    assert jobs[0]["text"] == "The earth-element is hard.\n\nOf the earth-element. A meditation."


def test_a_chat_job_opens_the_chat_when_ready(jobs):
    job = ingest_jobs.create(_scan_pdf(2), filename="scan.pdf", kind="chat",
                             options={"conversation_name": "", "system_prompt_key": "default"})
    _run_all()
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "done"
    conv = conv_store.get(done["result"]["conversation_id"])
    assert conv["name"] == "Doc: scan.pdf"
    loaded = [m["content"] for m in conv["messages"] if m["role"] == "user"]
    assert loaded and "text of call 1" in loaded[0]
    assert jobs[0]["source_type"] == "pdf" and jobs[0]["identifier"] == "scan.pdf"


def test_a_scan_with_no_text_fails_with_a_reason(jobs, monkeypatch):
    monkeypatch.setattr(extract, "_tesseract", lambda png: "   ")
    job = ingest_jobs.create(_scan_pdf(2), filename="blank.pdf", kind="library",
                             options={"title": "b", "source_type": "pdf", "identifier": "blank.pdf"})
    _run_all()
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "failed" and "no text" in done["error"]
    assert jobs == []


def test_a_worker_crash_fails_the_job(jobs, monkeypatch):
    async def crash(job_dir, on_progress):
        return -1, "MemoryError"

    monkeypatch.setattr(ingest_jobs, "_read_pages", crash)
    job = ingest_jobs.create(_scan_pdf(2), filename="x.pdf", kind="library",
                             options={"title": "x", "source_type": "pdf", "identifier": "x.pdf"})
    _run_all()
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "failed" and "MemoryError" in done["error"]


def test_a_storage_error_fails_the_job(jobs, monkeypatch):
    async def broken(**kw):
        return {"error": "embed: connection refused", "chunks_stored": 0}

    monkeypatch.setattr(ingest_jobs.mem, "store_knowledge", broken)
    job = ingest_jobs.create(_scan_pdf(2), filename="x.pdf", kind="library",
                             options={"title": "x", "source_type": "pdf", "identifier": "x.pdf"})
    _run_all()
    assert "connection refused" in ingest_jobs.get(job["id"])["error"]


def test_jobs_run_one_at_a_time_oldest_first(jobs):
    a = ingest_jobs.create(_scan_pdf(1), filename="a.pdf", kind="library",
                           options={"title": "a", "source_type": "pdf", "identifier": "a.pdf"})
    b = ingest_jobs.create(_scan_pdf(1), filename="b.pdf", kind="library",
                           options={"title": "b", "source_type": "pdf", "identifier": "b.pdf"})
    _run_all()
    assert [s["title"] for s in jobs] == ["a", "b"]
    assert ingest_jobs.get(a["id"])["status"] == ingest_jobs.get(b["id"])["status"] == "done"


# ── restarts and cancelling ──────────────────────────────────────────────────

def test_a_job_running_at_restart_resumes_from_its_saved_pages(jobs):
    job = ingest_jobs.create(_scan_pdf(3), filename="r.pdf", kind="library",
                             options={"title": "r", "source_type": "pdf", "identifier": "r.pdf"})
    job_dir = ingest_jobs.JOBS_DIR / job["id"]
    (job_dir / "pages.jsonl").write_text(json.dumps({"i": 0, "text": "saved before"}) + "\n")
    ingest_jobs._save({**ingest_jobs.get(job["id"]), "status": "running", "attempts": 1})
    ingest_jobs.recover()
    assert ingest_jobs.get(job["id"])["status"] == "queued"
    _run_all()
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "done"
    assert jobs[0]["text"].startswith("saved before\n\ntext of call 1")


def test_a_job_that_never_gets_further_is_given_up(jobs):
    job = ingest_jobs.create(_scan_pdf(3), filename="s.pdf", kind="library",
                             options={"title": "s", "source_type": "pdf", "identifier": "s.pdf"})
    for _ in range(ingest_jobs.MAX_STALLS):
        ingest_jobs._save({**ingest_jobs.get(job["id"]), "status": "running"})
        ingest_jobs.recover()                           # restarted, no new page
    done = ingest_jobs.get(job["id"])
    assert done["status"] == "failed" and "restarted" in done["error"]


def test_cancel_a_queued_job(jobs):
    job = ingest_jobs.create(_scan_pdf(1), filename="c.pdf", kind="library",
                             options={"title": "c", "source_type": "pdf", "identifier": "c.pdf"})
    assert ingest_jobs.cancel(job["id"])["status"] == "cancelled"
    _run_all()
    assert jobs == []
    assert not (ingest_jobs.JOBS_DIR / job["id"] / "upload.pdf").exists()
    assert ingest_jobs.cancel("nope") is None


def test_finished_jobs_are_pruned_to_the_newest(jobs, monkeypatch):
    monkeypatch.setattr(ingest_jobs, "KEEP_FINISHED", 2)
    ids = [ingest_jobs.create(_scan_pdf(1), filename=f"{i}.pdf", kind="library",
                              options={"title": str(i), "source_type": "pdf", "identifier": f"{i}.pdf"})["id"]
           for i in range(4)]
    _run_all()
    assert [j["id"] for j in ingest_jobs.list_jobs()] == ids[:1:-1]


def test_public_view_has_no_paths_or_text(jobs):
    job = ingest_jobs.create(_scan_pdf(1), filename="p.pdf", kind="library",
                             options={"title": "p", "source_type": "pdf", "identifier": "p.pdf"})
    view = ingest_jobs.public(job)
    assert set(view) == {"id", "filename", "kind", "status", "pages_total", "pages_done",
                         "created_at", "finished_at", "error", "result"}


# ── the upload routes ────────────────────────────────────────────────────────

@pytest.fixture
def client(jobs, monkeypatch):
    import admin_routes
    import auth
    import ingest

    monkeypatch.setattr(extract, "CFG", dataclasses.replace(extract.CFG, ocr_job_pages=2))
    monkeypatch.setattr(admin_routes, "CFG", dataclasses.replace(admin_routes.CFG, memory_enabled=True))
    app = FastAPI()
    app.include_router(admin_routes.router)
    app.include_router(ingest.router)
    app.dependency_overrides = {auth.verify_api_key: lambda: None}
    return TestClient(app)


def test_library_upload_of_a_big_scan_returns_a_job(client):
    r = client.post("/v1/memory/ingest", data={"title": "Big", "source_type": "document"},
                    files={"file": ("big.pdf", io.BytesIO(_scan_pdf(2)), "application/pdf")})
    assert r.status_code == 202
    job = r.json()["job"]
    assert job["status"] == "queued" and job["pages_total"] == 2 and job["kind"] == "library"
    assert client.get(f"/v1/ingest/jobs/{job['id']}").json()["id"] == job["id"]
    assert [j["id"] for j in client.get("/v1/ingest/jobs").json()["jobs"]] == [job["id"]]
    assert client.post(f"/v1/ingest/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    assert client.get("/v1/ingest/jobs/nope").status_code == 404


def test_chat_upload_of_a_big_scan_returns_a_job(client):
    r = client.post("/v1/ingest/document/conversation",
                    files={"file": ("big.pdf", io.BytesIO(_scan_pdf(2)), "application/pdf")})
    assert r.status_code == 202 and r.json()["job"]["kind"] == "chat"


def test_a_small_scan_is_still_read_at_once(client, jobs):
    r = client.post("/v1/memory/ingest", data={"title": "Small", "source_type": "document"},
                    files={"file": ("small.pdf", io.BytesIO(_scan_pdf(1)), "application/pdf")})
    assert r.status_code == 200
    assert jobs[0]["text"] == "text of call 1"
