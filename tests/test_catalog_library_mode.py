"""Library mode answers "what is in my library" from the catalog.

Questions naming the library ("in my library", "my library") go to library
mode, which offers no tools and searches passages from at most 6 sources:
"List everything in my library" saw 6 of 22. A question about what the
library holds now gets the catalog (every upload and note, with summaries)
instead; a question about what the books say keeps the passage search.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

import chat
import memory as mem

CATALOG = ["Which books in my library are about medicine?",
           "What's in my library?",
           "List everything in my library",
           "List all the books in my library about mysticism",
           "Is there a book in my library about the common core of all religions?",
           "Do I have any documents in my library on radios?",
           "How many books are in my library?",
           "What titles are in the library?"]
CONTENT = ["What does my library say about the principle of correspondence?",
           "From my library, what is Marcuse's argument in Repressive Tolerance?",
           "Which book in my library mentions eczema?",
           "What does the book in my library say about lead water?",
           "Quote my library on Jekyll Island"]


@pytest.mark.parametrize("q", CATALOG)
def test_catalog_questions(q):
    assert chat.catalog_question(q)


@pytest.mark.parametrize("q", CONTENT)
def test_content_questions_keep_the_passage_search(q):
    assert not chat.catalog_question(q)


@pytest.mark.parametrize("q,topic", [
    ("Which books in my library are about medicine?", True),
    ("Do I have any documents in my library on radios?", True),
    ("What's in my library?", False),
    ("List everything in my library", False),
    ("How many books are in my library?", False),
])
def test_a_topic_only_when_one_is_named(q, topic):
    assert (chat.catalog_topic(q) == q) is topic
    assert (chat.catalog_topic(q) is None) is (not topic)


ENTRY = {"source_id": "s1", "source_type": "pdf",
         "title": "Practical Home Physician (practicalhomephy00lyma.pdf)",
         "identifier": "practicalhomephy00lyma.pdf", "summary": "A medical guide.",
         "topics": ["medicine"], "passages": 4762, "score": None, "timestamp": ""}


def test_catalog_chunks_render_as_the_catalog():
    chunks = mem.catalog_chunks({"entries": [ENTRY], "total": 1}, None)
    assert chunks[0]["score"] == 0.0 and chunks[0]["title"].startswith("Practical")
    block = mem.build_context_block(chunks, max_chars=12000, query="What's in my library?")
    assert block.startswith("LIBRARY CATALOG: 1 uploaded files and notes, newest first")
    assert "[L1] Practical Home Physician (practicalhomephy00lyma.pdf) (pdf, 4,762 passages)" in block
    assert "QUERY TOPICS" not in block


def test_mixed_chunks_render_as_passages():
    chunks = mem.catalog_chunks({"entries": [ENTRY], "total": 1}, None)
    passage = {"title": "t", "text": "x", "source_type": "pdf", "identifier": "i",
               "timestamp": "", "score": 0.8}
    assert "LIBRARY CATALOG" not in mem.build_context_block(chunks + [passage])


def test_the_catalog_gets_its_own_preamble():
    # Under the passage rules ("the closest match is [L#]"), "Is there a book in
    # my library about cooking?" said a cookbook "may be cataloged under a
    # different title", against the catalog's "these are the only ones".
    block = mem.build_context_block(mem.catalog_chunks({"entries": [ENTRY], "total": 1}, None))
    prompt = chat._library_block_prompt(block, primary=True)
    assert prompt.startswith("THE USER'S LIBRARY CATALOG")
    assert "say plainly that none" in prompt and "QUERY TOPICS" not in prompt
    assert prompt.endswith(block)
    passages = chat._library_block_prompt("[L1] passage", primary=True)
    assert passages.startswith("RELEVANT CONTEXT FROM THE USER'S LIBRARY")


def _resolve(monkeypatch, q):
    seen = {"deep": 0}

    async def catalog(topic, *, limit):
        seen["topic"], seen["limit"] = topic, limit
        return {"entries": [ENTRY], "total": 1}

    async def deep(*_a, **_kw):
        seen["deep"] += 1
        return [{"title": "p", "text": "passage", "source_type": "pdf",
                 "identifier": "p.pdf", "timestamp": "", "score": 0.8}]

    async def none(*_a, **_kw):
        return []
    monkeypatch.setattr(mem, "catalog", catalog)
    monkeypatch.setattr(mem, "retrieve_deep", deep)
    monkeypatch.setattr(mem, "lookup_by_title", none)
    monkeypatch.setattr(mem, "lookup_by_identifier", none)
    monkeypatch.setattr(chat, "CFG", dataclasses.replace(chat.CFG, memory_enabled=True))
    out = asyncio.run(chat._resolve_context(q, None, False, False, use_search=False,
                                            use_memory=True, store=False))
    return out, seen


def test_library_mode_catalog_question_gets_the_catalog(monkeypatch):
    (_, chunks, _, signals, command), seen = _resolve(
        monkeypatch, "Which books in my library are about medicine?")
    assert command == "library" and "library_catalog" in signals
    assert seen["deep"] == 0 and seen["topic"] == "Which books in my library are about medicine?"
    assert chunks[0]["catalog_entry"]["title"].startswith("Practical Home Physician")


def test_library_mode_content_question_keeps_the_passage_search(monkeypatch):
    (_, chunks, _, signals, command), seen = _resolve(
        monkeypatch, "What does my library say about lead water?")
    assert command == "library" and "library_catalog" not in signals
    assert seen["deep"] == 1 and "topic" not in seen
    assert chunks[0]["text"] == "passage"
