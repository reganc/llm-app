"""library_catalog: what is in the library, one entry per uploaded file or note.

"Which books do I have about X" went through library_search, a top-5 passage
search: it can only name books one of whose passages happens to score well,
and never says what else is there. The catalog lists every upload and note
with its refined title and summary, most relevant to the topic first; the
model chooses from the summaries. Measured 2026-12-14, a topic's best book
summary scores 0.49-0.70 and unrelated topics reach 0.48 ("cooking"), so no
cutoff separates them: every entry is listed, in order.
"""
from __future__ import annotations

import asyncio
import dataclasses

import agent
import memory as mem

BOOK = {"source_id": "s1", "source_type": "pdf",
        "title": "Practical Home Physician (practicalhomephy00lyma.pdf)",
        "identifier": "practicalhomephy00lyma.pdf",
        "summary": "This 19th-century medical guide offers plain-English instructions.",
        "topics": ["household medicine", "hygiene"], "passages": 4762, "score": 0.64,
        "timestamp": ""}
NOTE = {"source_id": "s2", "source_type": "manual", "title": "A history of the Freemasons",
        "identifier": "A history of the Freemasons", "summary": "", "topics": [],
        "passages": 1, "score": 0.41, "timestamp": ""}


# ── the tool ────────────────────────────────────────────────────────────────
def test_offered_with_library_search():
    names = [t["function"]["name"] for t in agent.tools_for(web=True, library=True)]
    assert names == ["web_search", "library_search", "library_catalog"]
    assert [t["function"]["name"] for t in agent.tools_for(web=True, library=False)] \
        == ["web_search"]


def _run_catalog(monkeypatch, entries, total=None, query="medicine"):
    seen = {}

    async def catalog(topic, *, limit):
        seen["topic"], seen["limit"] = topic, limit
        return {"entries": entries, "total": len(entries) if total is None else total}
    monkeypatch.setattr(mem, "catalog", catalog)
    trace = agent.Trace()
    trace.renumber("[L1] an earlier library result")
    msg = asyncio.run(agent.execute(
        {"function": {"name": "library_catalog", "arguments": {"query": query}}},
        trace, allowed={"library_catalog"}, store=False))
    return msg["content"], trace, seen


def test_entries_are_numbered_after_earlier_markers_and_recorded(monkeypatch):
    out, trace, seen = _run_catalog(monkeypatch, [BOOK, NOTE])
    assert seen["topic"] == "medicine"
    assert "[L2] Practical Home Physician (practicalhomephy00lyma.pdf)" in out
    assert "[L3] A history of the Freemasons" in out
    assert trace.markers["L"] == 3
    assert trace.sources["L2"]["title"].startswith("Practical Home Physician")
    assert "19th-century medical guide" in trace.texts["L2"]
    assert trace.calls == [{"name": "library_catalog", "query": "medicine", "status": "ok"}]


def test_the_block_says_what_it_is_and_is_not(monkeypatch):
    out, _, _ = _run_catalog(monkeypatch, [BOOK, NOTE])
    low = out.lower()
    assert "most relevant to 'medicine' first" in low
    assert "not recorded" in low and "publication" in low   # no invented years
    assert "library_search" in out                          # where the contents are
    assert "household medicine" in out and "4,762 passages" in out
    assert "(no summary yet)" in out


def test_all_lists_newest_first_without_a_topic(monkeypatch):
    # Without a topic there is no similarity: recorded entries still need a
    # number, or the response's memory summary compared None > None (a 500
    # for "What books have I saved?").
    out, trace, seen = _run_catalog(monkeypatch, [{**BOOK, "score": None}], query="all")
    assert seen["topic"] is None
    assert "newest first" in out.lower()
    assert [c["score"] for c in trace.library_chunks] == [0.0]


def test_no_match_is_said_plainly(monkeypatch):
    # Asked "Do I have any books on cooking?", it offered the medical guide as
    # "useful for culinary purposes".
    out, _, _ = _run_catalog(monkeypatch, [BOOK], query="cooking")
    assert "if none is about the topic, say so" in out.lower()


def test_notes_are_called_notes(monkeypatch):
    # source_type "manual" is a note the user wrote; shown as "manual", the
    # model called it "a manual about President Trump".
    out, _, _ = _run_catalog(monkeypatch, [NOTE])
    assert "[L2] A history of the Freemasons (note, 1 passage)" in out


def test_more_than_shown_is_said(monkeypatch):
    out, _, _ = _run_catalog(monkeypatch, [BOOK], total=45)
    assert "44 more" in out


def test_an_empty_library_says_so(monkeypatch):
    out, trace, _ = _run_catalog(monkeypatch, [])
    assert out.startswith("The library has no uploaded files or notes")
    assert trace.markers["L"] == 1


def test_a_named_catalog_entry_must_be_cited(monkeypatch):
    # The catalog's entries are library sources like any other: an answer
    # naming one without a marker gets the citation retry (agent._repair).
    _, trace, _ = _run_catalog(monkeypatch, [BOOK])
    assert agent.uses_library("You have Practical Home Physician.", trace)


# ── memory.catalog ──────────────────────────────────────────────────────────
class _Cursor:
    def __init__(self, rows):
        self.rows, self.sql = rows, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, sql, args=()):
        self.sql.append((sql, args))

    async def fetchall(self):
        return self.rows


class _Pool:
    def __init__(self, cur):
        self.cur = cur

    def connection(self):
        pool = self

        class _Conn:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def cursor(self):
                return pool.cur
        return _Conn()


def _row(sid, stype, title, ident, ts, total, refined, tl_dr, topics, score):
    return (sid, stype, title, ident, ts, total, refined, tl_dr, topics, score)


def _fake(monkeypatch, rows):
    cur = _Cursor(rows)
    monkeypatch.setattr(mem, "_pool", _Pool(cur))
    monkeypatch.setattr(mem, "CFG", dataclasses.replace(mem.CFG, memory_enabled=True))
    monkeypatch.setattr(mem, "is_available", lambda: True)

    async def embed(_t):
        return [0.0] * 768
    monkeypatch.setattr(mem, "_embed_one", embed)
    return cur


ROWS = [
    _row("a", "pdf", "practicalhomephy00lyma.pdf", "practicalhomephy00lyma.pdf", None, 4762,
         "Practical Home Physician", "A medical guide.", ["medicine", "hygiene"], 0.64),
    _row("b", "txt", "THE SECRET COVENANT.txt", "THE SECRET COVENANT.txt", None, 14,
         "THE SECRET COVENANT", "A text.", None, 0.51),
    _row("c", "pdf", "new.pdf", "new.pdf", None, 9, None, None, None, None),
    _row("d", "document", "studiesinislamic029320mbp.pdf", "studiesinislamic029320mbp.pdf",
         None, 1179, "Studies in Islamic Mysticism", "Sufism.", ["sufism"], 0.70),
]


def test_catalog_ranks_by_topic_and_labels_titles(monkeypatch):
    cur = _fake(monkeypatch, ROWS)
    out = asyncio.run(mem.catalog("sufism", limit=3))
    assert out["total"] == 4
    assert [e["source_id"] for e in out["entries"]] == ["d", "a", "b"]  # unsummarised last
    first = out["entries"][0]
    assert first["title"] == "Studies in Islamic Mysticism (studiesinislamic029320mbp.pdf)"
    assert first["summary"] == "Sufism." and first["topics"] == ["sufism"]
    assert out["entries"][2]["title"] == "THE SECRET COVENANT.txt"
    sql, args = cur.sql[0]
    assert "chunk_index = 0" in sql and "chunk_index = -1" in sql
    assert set(args[-1]) == mem.UPLOAD_SOURCE_TYPES


def test_catalog_without_a_topic_skips_the_embedding(monkeypatch):
    _fake(monkeypatch, ROWS)

    async def boom(_t):
        raise AssertionError("no embedding without a topic")
    monkeypatch.setattr(mem, "_embed_one", boom)
    out = asyncio.run(mem.catalog(None, limit=30))
    assert len(out["entries"]) == 4


def test_catalog_off_or_failing_is_empty(monkeypatch):
    monkeypatch.setattr(mem, "CFG", dataclasses.replace(mem.CFG, memory_enabled=False))
    assert asyncio.run(mem.catalog("x", limit=5)) == {"entries": [], "total": 0}
