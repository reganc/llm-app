"""A chat opened on an uploaded document answers from the whole document.

The chat holds only the first 12,000 characters. For The Practical Home
Physician (1,214 pages) that is the table of contents, and the library search
ranged over every saved source and laid the book out from its first match, so
"What is the various treatments for eczema in this book?" was answered from
the contents page ("Stage of eruption… disquamation"). Now the chat's own
document is searched, contents and index pages are left out, and the best
passages are kept.
"""
from __future__ import annotations

import asyncio
import dataclasses

import chat
import memory as mem

# Real pieces of the book, as stored after the PyMuPDF change.
CONTENTS = ("TABLE OF CONTENTS. CONSTITUTIONAL DISEASES. Remarks: Specific Fevers—Eruptive "
            "Fevers.—Small-Pox: Stage of invasion;. Stage of eruption, cause, treatment.— "
            "Varioloid— Vaccination— Chicken Pox; Symptoms, treatment. Scarlet Fever : cause, "
            "symptoms, stage of disquamation, treatment.—Measles: symptoms, treatment.")
INDEX = ("Dysentery, Epidemic 215 Disinfection 1070 Dysmenorrhoea 892 Dislocations 800 "
         "Dyspepsia 193 Ecezma—Salt Rheum 382 Erysipelas 736 Eggs 1086 Erythema 418")
BODY = ("In almost every case careful attention to the diet constitutes an important part "
        "of the treatment, and the patient should avoid such excesses in eating or drinking "
        "as evidently disturb the digestion. Washerwomen derive much good from rubber gloves.")


def test_contents_and_index_pages_are_listings():
    assert mem.is_listing(CONTENTS)
    assert mem.is_listing(INDEX)
    assert not mem.is_listing(BODY)


def test_source_id_matches_what_storage_uses():
    assert mem.source_id_for("pdf", "book.pdf") == mem._source_id("pdf", "book.pdf")


def _row(idx, text, score=0.7):
    # (source_id, source_type, title, identifier, timestamp, chunk_index,
    #  total_chunks, text, score, in_vector, in_bm25)
    return ("sid", "pdf", "book.pdf", "book.pdf", None, idx, 5000, text, score, True, True)


def _fake_search(monkeypatch, rows):
    seen = {}

    async def embed(_q):
        return [0.0] * 768

    async def candidates(query, emb, n, *, source_id=None):
        seen["source_id"] = source_id
        return rows

    monkeypatch.setattr(mem, "CFG", dataclasses.replace(mem.CFG, memory_enabled=True))
    monkeypatch.setattr(mem, "is_available", lambda: True)
    monkeypatch.setattr(mem, "_embed_one", embed)
    monkeypatch.setattr(mem, "_hybrid_candidate_rows", candidates)
    return seen


def test_best_passages_first_listings_dropped_document_order(monkeypatch):
    rows = [_row(9, CONTENTS, 0.72), _row(1599, "Oxide of zinc, two drachms. Lead water, two drachms. " * 5, 0.71),
            _row(4694, INDEX), _row(1583, "Cause of eczema. " * 10), _row(1584, "Arnica. " * 10)]
    seen = _fake_search(monkeypatch, rows)
    out = asyncio.run(mem.retrieve_in_source("eczema treatments", "sid", max_chars=12000))
    assert seen["source_id"] == "sid"
    assert "TABLE OF CONTENTS" not in out["text"] and "Erysipelas" not in out["text"]
    # 1583 and 1584 are adjacent; 1599 is further on.
    assert out["text"].index("Cause of eczema") < out["text"].index("Arnica") < out["text"].index("Oxide of zinc")
    assert out["text"].count("[…]") == 1
    assert out["title"] == "book.pdf" and out["rendered_chunks"] == 3


def test_budget_keeps_the_best_and_always_one(monkeypatch):
    rows = [_row(10, "best " * 200), _row(20, "second " * 200), _row(30, "third " * 200)]
    _fake_search(monkeypatch, rows)
    out = asyncio.run(mem.retrieve_in_source("q", "sid", max_chars=2500))
    assert "best" in out["text"] and "second" in out["text"] and "third" not in out["text"]
    out = asyncio.run(mem.retrieve_in_source("q", "sid", max_chars=10))
    assert out["rendered_chunks"] == 1 and "best" in out["text"]


def test_only_listings_means_nothing(monkeypatch):
    _fake_search(monkeypatch, [_row(9, CONTENTS), _row(4694, INDEX)])
    assert asyncio.run(mem.retrieve_in_source("q", "sid")) is None


def test_document_of_a_chat():
    doc = {"source": {"filename": "book.pdf", "source_type": "pdf", "truncated": True}}
    assert chat._document_of(doc) == mem.source_id_for("pdf", "book.pdf")
    whole = {"source": {"filename": "short.pdf", "source_type": "pdf", "truncated": False}}
    assert chat._document_of(whole) is None            # already all in the chat
    assert chat._document_of({"source": {"url": "https://x.test", "truncated": True}}) is None
    assert chat._document_of({}) is None


def _resolve(monkeypatch, bundle, command=None):
    calls = []

    async def in_source(query, sid, *, max_chars):
        calls.append((query, sid, max_chars))
        return bundle

    async def retrieve(*_a, **_k):
        return []

    monkeypatch.setattr(chat.mem, "retrieve_in_source", in_source)
    monkeypatch.setattr(chat.mem, "retrieve", retrieve)
    out = asyncio.run(chat._resolve_context(
        "What is the various treatments for eczema in this book?", command, False, False,
        use_search=False, use_memory=True, document="sid"))
    return out, calls


def test_document_chat_answers_from_its_document_in_library_mode(monkeypatch):
    bundle = {"text": BODY, "title": "book.pdf", "score": 0.7}
    (search, chunks, two_pass, signals, command), calls = _resolve(monkeypatch, bundle)
    assert calls == [("What is the various treatments for eczema in this book?", "sid",
                      chat._LIBRARY_MAX_CHARS)]
    assert chunks == [bundle] and command == "library" and search is None and not two_pass
    assert "document_chat" in signals


def test_a_typed_command_still_wins(monkeypatch):
    async def web(query, *, store):
        return {"context_text": "web"}

    monkeypatch.setattr(chat, "_x_or_web", web)
    (search, _, _, _, command), calls = _resolve(monkeypatch, {"text": BODY}, command="x")
    assert calls == [] and command == "x" and search == {"context_text": "web"}


def test_nothing_found_falls_back_to_the_usual_search(monkeypatch):
    (_, chunks, _, signals, command), calls = _resolve(monkeypatch, None)
    assert len(calls) == 1 and chunks == [] and command is None
    assert "document_chat" not in signals
