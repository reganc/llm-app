"""Ingest URLs and documents into RAG memory + answer questions."""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import conversations as conv_store
import crawler
import ingest_jobs
import memory as mem
import ollama as oll
from auth import verify_api_key
from config import CFG, get_active_model
from extract import extract_file, extract_url, needs_background, truncate
from prompts import get_system_prompt

log = logging.getLogger("llm-api.ingest")

router = APIRouter(prefix="/v1/ingest", tags=["ingest"], dependencies=[Depends(verify_api_key)])

# How long a route waits for memory storage before answering "storing".
# Storage itself is never cancelled — a full book can take minutes to embed.
MEMORY_STORE_WAIT_S = 30.0

# Strong refs: asyncio only keeps weak references to tasks, so an
# un-awaited create_task() can be garbage-collected mid-flight.
_background: set[asyncio.Task] = set()


def _store_document(extracted: dict, *, title: str, identifier: str) -> asyncio.Task:
    """Store the *full* extracted text (not the prompt-capped `text`)."""
    task = asyncio.create_task(mem.store_knowledge(
        text=extracted.get("full_text") or extracted["text"], title=title,
        source_type=extracted["source_type"], identifier=identifier,
    ))
    _background.add(task)
    task.add_done_callback(_background.discard)
    return task


async def _await_store(task: asyncio.Task) -> dict:
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=MEMORY_STORE_WAIT_S)
    except asyncio.TimeoutError:
        return {"status": "storing",
                "detail": "large document — still embedding in the background"}
    except Exception as e:
        log.warning("memory store failed: %s", e)
        return {"error": f"memory store failed: {e}"}


def _build_messages(extracted: dict, question: str, system_key: str | None) -> list[dict]:
    source_label = extracted.get("url") or extracted.get("filename") or "document"
    title = extracted.get("title") or source_label
    note = ("\n\n[NOTE: Source text was truncated to fit context window.]"
            if extracted.get("truncated") else "")
    content = (
        f"SOURCE: {source_label}\n"
        f"TITLE: {title}\n"
        f"{'─' * 60}\n"
        f"{extracted['text']}{note}\n"
        f"{'─' * 60}\n\n"
        f"QUESTION: {question}"
    )
    return [
        {"role": "system", "content": get_system_prompt(system_key)},
        {"role": "user", "content": content},
    ]


class UrlIngestRequest(BaseModel):
    url: str
    question: str = "Summarise the key points of this article."
    model: str = Field(default_factory=get_active_model)
    temperature: float = Field(default=0.3, ge=0.0, le=1.0)
    max_tokens: int = 3000
    system_prompt_key: str | None = None


class UrlConvRequest(BaseModel):
    url: str
    conversation_name: str | None = None
    system_prompt_key: str = "default"
    model: str = Field(default_factory=get_active_model)


@router.post("/url")
async def ingest_url_route(req: UrlIngestRequest):
    extracted = await extract_url(req.url)
    if extracted["error"]:
        raise HTTPException(422, extracted["error"])

    mem_task = None
    if CFG.memory_enabled and extracted.get("text"):
        mem_task = _store_document(extracted, title=extracted["title"] or req.url,
                                   identifier=req.url)

    messages = _build_messages(extracted, req.question, req.system_prompt_key)
    payload = oll.build_payload(messages, req.model,
                                temperature=req.temperature,
                                max_tokens=min(req.max_tokens, CFG.max_tokens))
    data = await oll.chat(payload)
    reply = data.get("message", {}).get("content", "")

    mem_result = await _await_store(mem_task) if mem_task else None

    return {
        "answer": reply,
        "source": {
            "url": extracted.get("url"),
            "title": extracted["title"],
            "source_type": extracted["source_type"],
            "char_count": extracted["char_count"],
            "truncated": extracted["truncated"],
        },
        "memory": mem_result,
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }


@router.post("/url/conversation")
async def ingest_url_to_conversation(req: UrlConvRequest):
    extracted = await extract_url(req.url)
    if extracted["error"]:
        raise HTTPException(422, extracted["error"])
    title = extracted.get("title") or req.url
    name = req.conversation_name or f"Article: {title[:50]}"
    note = ("\n\n[NOTE: Content was truncated to fit context window.]"
            if extracted.get("truncated") else "")
    body = (
        f"The following article has been loaded for analysis.\n\n"
        f"SOURCE: {extracted.get('url', req.url)}\n"
        f"TITLE: {title}\n{'─' * 60}\n"
        f"{extracted['text']}{note}\n{'─' * 60}\n\n"
        f"I'm ready to answer questions about this content."
    )
    conv = conv_store.create(
        name=name,
        system_prompt_key=req.system_prompt_key,
        extra={"source": {
            "url": extracted.get("url"),
            "title": title,
            "source_type": extracted["source_type"],
            "char_count": extracted["char_count"],
            "truncated": extracted["truncated"],
        }},
    )
    conv_store.append_message(conv["id"], "user",
                              f"Please load this article:\n\nSOURCE: {extracted.get('url', req.url)}\n"
                              f"TITLE: {title}\n\n{extracted['text']}{note}")
    conv_store.append_message(conv["id"], "assistant", body)
    if CFG.memory_enabled:
        _store_document(extracted, title=title, identifier=req.url)
    return {"conversation_id": conv["id"], "name": name,
            "source": conv.get("source")}


class SiteIngestRequest(BaseModel):
    url: str
    max_pages: int = Field(default=25, ge=1, le=500)
    max_depth: int = Field(default=2, ge=0, le=6)
    force_local: bool = False
    # When true, URLs already ingested under this seed are skipped so
    # consecutive runs walk past the per-job page cap on large sites.
    resume: bool = True


@router.post("/site")
async def ingest_site_route(req: SiteIngestRequest):
    if not CFG.memory_enabled:
        raise HTTPException(409, "MEMORY_ENABLED=false; cannot ingest a site")
    job = await crawler.start_crawl(
        seed_url=req.url,
        max_pages=req.max_pages,
        max_depth=req.max_depth,
        force_local=req.force_local,
        resume=req.resume,
    )
    return job.to_status()


@router.get("/site/{job_id}")
async def ingest_site_status(job_id: str):
    status = await crawler.get_job(job_id)
    if not status:
        raise HTTPException(404, f"unknown crawl job: {job_id}")
    return status


@router.get("/site")
async def ingest_site_list(limit: int = 20):
    return {"jobs": await crawler.list_jobs(limit=limit)}


@router.post("/document")
async def ingest_document_route(
    file: UploadFile = File(...),
    question: str = Form("Summarise the key points of this document."),
    model: str | None = Form(None),
    temperature: float = Form(0.3),
    max_tokens: int = Form(3000),
    system_prompt_key: str = Form("default"),
):
    model = model or get_active_model()
    extracted = await extract_file(file)
    if extracted["error"]:
        raise HTTPException(422, extracted["error"])
    if not extracted["text"].strip():
        raise HTTPException(422, "No text could be extracted")

    messages = _build_messages(extracted, question, system_prompt_key)
    payload = oll.build_payload(messages, model,
                                temperature=temperature,
                                max_tokens=min(max_tokens, CFG.max_tokens))

    mem_task = None
    if CFG.memory_enabled:
        mem_task = _store_document(extracted, title=extracted["filename"],
                                   identifier=extracted["filename"])

    data = await oll.chat(payload)
    reply = data.get("message", {}).get("content", "")
    mem_result = await _await_store(mem_task) if mem_task else None

    return {
        "answer": reply,
        "source": {
            "filename": extracted["filename"],
            "source_type": extracted["source_type"],
            "char_count": extracted["char_count"],
            "truncated": extracted["truncated"],
        },
        "memory": mem_result,
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }


def open_document_chat(full_text: str, *, filename: str, source_type: str,
                       conversation_name: str = "",
                       system_prompt_key: str = "default") -> dict:
    """A chat that starts with the document loaded (its first part, if long).
    Used by the chat upload and by ingest_jobs when a big scan is ready."""
    text, truncated = truncate(full_text)
    name = conversation_name or f"Doc: {filename}"
    note = ("\n\n[NOTE: Document was truncated to fit context window.]"
            if truncated else "")
    doc_block = f"FILE: {filename}\n{'─' * 60}\n{text}{note}\n{'─' * 60}"
    conv = conv_store.create(
        name=name, system_prompt_key=system_prompt_key,
        extra={"source": {
            "filename": filename,
            "source_type": source_type,
            "char_count": len(full_text),
            "truncated": truncated,
        }},
    )
    conv_store.append_message(conv["id"], "user", f"Please load this document:\n\n{doc_block}")
    conv_store.append_message(
        conv["id"], "assistant",
        f"Document loaded: {filename} ({len(full_text):,} chars"
        f"{'; this chat sees the first part, the full text is in your library' if truncated else ''}"
        f"). Ready for questions.",
    )
    return conv


@router.post("/document/conversation")
async def ingest_document_to_conversation(
    file: UploadFile = File(...),
    conversation_name: str = Form(""),
    system_prompt_key: str = Form("default"),
    model: str | None = Form(None),
):
    raw = await file.read()
    if await asyncio.to_thread(needs_background, raw):
        job = await ingest_jobs.submit(
            raw, filename=file.filename or "document.pdf", kind="chat",
            options={"conversation_name": conversation_name,
                     "system_prompt_key": system_prompt_key})
        return JSONResponse({"job": ingest_jobs.public(job)}, status_code=202)
    await file.seek(0)
    extracted = await extract_file(file)
    if extracted["error"]:
        raise HTTPException(422, extracted["error"])
    if not extracted["text"].strip():
        raise HTTPException(422, "No text could be extracted")

    filename = extracted["filename"]
    conv = open_document_chat(
        extracted.get("full_text") or extracted["text"], filename=filename,
        source_type=extracted["source_type"], conversation_name=conversation_name,
        system_prompt_key=system_prompt_key)
    if CFG.memory_enabled:
        _store_document(extracted, title=filename, identifier=filename)
    return {"conversation_id": conv["id"], "name": conv["name"], "source": conv.get("source")}


# ── Background jobs (big scanned PDFs, see ingest_jobs) ─────────────────────
@router.get("/jobs")
async def list_ingest_jobs(limit: int = 20):
    return {"jobs": [ingest_jobs.public(j) for j in ingest_jobs.list_jobs(max(1, min(limit, 50)))]}


@router.get("/jobs/{job_id}")
async def get_ingest_job(job_id: str):
    job = ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "No such upload job")
    return ingest_jobs.public(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel_ingest_job(job_id: str):
    job = ingest_jobs.cancel(job_id)
    if not job:
        raise HTTPException(404, "No such upload job")
    return ingest_jobs.public(job)
