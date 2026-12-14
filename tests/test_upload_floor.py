"""Uploads and notes clear the relevance gate at a lower score than other sources.

Book-level questions score lower against the right book than a page-level
question does: "home physician remedies" matched Practical Home Physician at
0.667 and was dropped by the 0.70 floor. Measured 2026-12-14 on 20 such
questions and 20 unrelated ones, live library: at 0.70 the right book was kept
for 14/20; at 0.65, 19/20 (library_search) and 20/20 (pre-fetch), and no
unrelated question kept any upload. At 0.60 two did (chess → Kybalion). Pages
saved from searches stay at 0.70: unrelated ones reach 0.63–0.67.

Only for the agent's library_search tool, where the model chose to look in
the library. Auto-recall keeps 0.70: the eval case "When did the Fed last
change rates?" pulled in the Federal Reserve book and lost its web search.
"""
from __future__ import annotations

import dataclasses

import agent
import chat
import memory as mem


def chunk(score, source_type, text="home remedies for a cold"):
    return {"score": score, "source_type": source_type, "text": text,
            "title": "t", "identifier": "i"}


Q = "home remedies"


def kept(chunks, *, upload=0.65, floor=0.70):
    return [(c["source_type"], c["score"])
            for c in mem.filter_relevant(chunks, Q, min_score=floor, upload_min_score=upload)]


def test_an_upload_between_the_floors_is_kept_a_web_page_is_not():
    assert kept([chunk(0.66, "pdf"), chunk(0.66, "bing"), chunk(0.66, "web")]) == [("pdf", 0.66)]


def test_below_the_upload_floor_is_dropped():
    assert kept([chunk(0.64, "pdf")]) == []


def test_every_upload_type_and_notes_count():
    for t in ("pdf", "txt", "docx", "md", "csv", "rtf", "document", "manual", "distilled"):
        assert kept([chunk(0.66, t)]) == [(t, 0.66)], t


def test_uploads_still_need_a_query_word():
    assert kept([chunk(0.69, "pdf", text="nothing in common here")]) == []


def test_the_upload_floor_never_raises_the_bar():
    assert kept([chunk(0.72, "pdf")], upload=0.75) == [("pdf", 0.72)]


def test_without_an_upload_floor_everything_uses_the_one_floor():
    assert mem.filter_relevant([chunk(0.66, "pdf")], Q, min_score=0.70) == []


def test_zero_still_disables_the_gate():
    assert len(mem.filter_relevant([chunk(0.1, "bing")], Q, min_score=0,
                                   upload_min_score=0.65)) == 1


def _cfg(monkeypatch, module):
    monkeypatch.setattr(module, "CFG", dataclasses.replace(
        module.CFG, memory_min_score=0.70, memory_min_score_uploads=0.65))


def test_auto_recall_keeps_the_one_floor(monkeypatch):
    # Auto-recall attaches to every question. With the lower floor, "When did
    # the Fed last change rates?" got the Federal Reserve book (0.68-0.695)
    # and was answered "August 1929" from it, with no web search.
    _cfg(monkeypatch, chat)
    assert chat._relevant([chunk(0.66, "pdf"), chunk(0.66, "bing")], Q) == []


def test_library_search_tool_uses_the_upload_floor(monkeypatch):
    import asyncio
    _cfg(monkeypatch, agent)

    async def retrieve(_q):
        return [chunk(0.66, "pdf"), chunk(0.66, "bing")]
    monkeypatch.setattr(mem, "retrieve", retrieve)
    monkeypatch.setattr(mem, "build_context_block", lambda c, **_kw: f"[L1] {len(c)} kept")
    trace = agent.Trace()
    out = asyncio.run(agent._library_search(Q, trace))
    assert out == "[L1] 1 kept" and len(trace.library_chunks) == 1
