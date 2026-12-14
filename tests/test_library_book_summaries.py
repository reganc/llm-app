"""A book's summary is searchable, and uploads are labelled by their title.

Asked in Telegram "What book in the /library is from 1899 about treating
illness. The title of the book", the bot answered "No exact match". The book
was there: practicalhomephy00lyma.pdf. The overnight refine pass had stored
its summary ("TITLE: Practical Home Physician … This 19th-century medical
guide …") as a chunk_index -1 row, the best match in the whole library for
that question (0.770), but every search filtered `chunk_index >= 0`, so the
summary was never found. The pages that were found carried only the file
name, so the model had no title to give.
"""
from __future__ import annotations

import asyncio
import dataclasses

import memory as mem

BOOK = "practicalhomephy00lyma.pdf"
GIST = ("TITLE: Practical Home Physician\n"
        "SUMMARY: This 19th-century medical guide offers plain-English instructions "
        "for household disease management, prevention, and treatment of wounds.")


# ── Labels ──────────────────────────────────────────────────────────────────
def test_an_upload_is_labelled_with_its_refined_title():
    assert (mem.display_title("pdf", BOOK, "Practical Home Physician")
            == "Practical Home Physician (practicalhomephy00lyma.pdf)")


def test_library_upload_and_text_files_are_labelled_too():
    assert mem.display_title("document", "studiesinislamic029320mbp.pdf",
                             "Studies in Islamic Mysticism").startswith("Studies in Islamic")
    assert mem.display_title("txt", "Abra-Melin-1898.txt",
                             "The Sacred Magic of Abra-Melin").startswith("The Sacred Magic")


def test_a_file_already_named_by_its_title_keeps_its_name():
    assert mem.display_title("pdf", "The Path of Purity.pdf", "The Path of Purity") \
        == "The Path of Purity.pdf"
    assert mem.display_title("txt", "THE SECRET COVENANT.txt", "THE SECRET COVENANT") \
        == "THE SECRET COVENANT.txt"


def test_web_pages_and_unrefined_sources_are_left_alone():
    # A page's own title is already a title; the model's rewording adds noise.
    assert mem.display_title("web", "Fed history - Wikipedia", "Federal Reserve") \
        == "Fed history - Wikipedia"
    assert mem.display_title("pdf", BOOK, None) == BOOK
    assert mem.display_title("pdf", BOOK, "  ") == BOOK


def test_a_summary_row_is_labelled_from_its_own_title_line():
    # The summary row is written after the metadata patch, so it has no
    # summary metadata of its own; its first line holds the title.
    assert mem.gist_title(GIST) == "Practical Home Physician"
    assert mem.gist_title("SUMMARY: no title line") is None
    assert mem.gist_title("") is None


# ── Which rows each search may return ───────────────────────────────────────
class _Cursor:
    def __init__(self, log, v_rows, b_rows):
        self.log, self.v_rows, self.b_rows, self.last = log, v_rows, b_rows, ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, sql, args=()):
        self.log.append(sql)
        self.last = sql

    async def fetchall(self):
        return self.b_rows if "ts_rank_cd" in self.last else self.v_rows


class _Conn:
    def __init__(self, cur):
        self.cur = cur

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def cursor(self):
        return self.cur


class _Pool:
    def __init__(self, cur):
        self.cur = cur

    def connection(self):
        return _Conn(self.cur)


def _v(cid, idx, text, distance, refined=None, title=BOOK, stype="pdf"):
    # chunk_id, source_id, source_type, title, identifier, timestamp,
    # chunk_index, total_chunks, text, distance, refined_title
    return (cid, "sid", stype, title, title, None, idx, 4762, text, distance, refined)


def _fake_pool(monkeypatch, v_rows=(), b_rows=()):
    sql: list[str] = []
    monkeypatch.setattr(mem, "_pool", _Pool(_Cursor(sql, list(v_rows), list(b_rows))))
    return sql


def _where(sql: list[str]) -> list[str]:
    return [s for s in sql if "FROM knowledge_chunks" in s]


def test_library_search_includes_book_summaries(monkeypatch):
    sql = _fake_pool(monkeypatch)
    asyncio.run(mem._hybrid_candidate_rows("book from 1899", [0.0] * 768, 5, gists=True))
    assert all("chunk_index >= -1" in s for s in _where(sql))
    assert len(_where(sql)) == 2  # vector and keyword


def test_searches_leave_summaries_out_unless_asked(monkeypatch):
    # retrieve_deep shows each source's summary itself; a document chat
    # wants that document's passages, not its summary.
    sql = _fake_pool(monkeypatch)
    asyncio.run(mem._hybrid_candidate_rows("eczema", [0.0] * 768, 5))
    asyncio.run(mem._hybrid_candidate_rows("eczema", [0.0] * 768, 5, source_id="sid"))
    asyncio.run(mem._hybrid_candidate_rows("eczema", [0.0] * 768, 5, source_id="sid",
                                           gists=True))
    assert all("chunk_index >= 0" in s for s in _where(sql))


def test_rows_carry_the_display_title(monkeypatch):
    _fake_pool(monkeypatch, v_rows=[
        _v("sid_gist", -1, GIST, 0.23),
        _v("sid_7", 7, "Treatment of endocarditis.", 0.26, refined="Practical Home Physician"),
        _v("w_1", 0, "Fed page", 0.3, refined="Federal Reserve", title="Fed - Wiki", stype="web"),
    ])
    rows = asyncio.run(mem._hybrid_candidate_rows("q", [0.0] * 768, 5, gists=True))
    titles = [r[2] for r in rows]
    assert titles == ["Practical Home Physician (practicalhomephy00lyma.pdf)"] * 2 + ["Fed - Wiki"]
    assert len(rows[0]) == 11  # callers unpack the documented shape


def test_retrieve_asks_for_summaries_and_returns_them_labelled(monkeypatch):
    seen = {}

    async def embed(_q):
        return [0.0] * 768

    async def candidates(query, emb, n, *, source_id=None, gists=False):
        seen["gists"] = gists
        return [("sid", "pdf", "Practical Home Physician (practicalhomephy00lyma.pdf)", BOOK,
                 None, -1, 4762, GIST, 0.77, True, False)]

    monkeypatch.setattr(mem, "CFG", dataclasses.replace(mem.CFG, memory_enabled=True))
    monkeypatch.setattr(mem, "is_available", lambda: True)
    monkeypatch.setattr(mem, "_embed_one", embed)
    monkeypatch.setattr(mem, "_hybrid_candidate_rows", candidates)
    out = asyncio.run(mem.retrieve("book from 1899 about treating illness",
                                   include_conversations=False))
    assert seen["gists"] is True
    assert out[0]["title"].startswith("Practical Home Physician")
    block = mem.build_context_block(out, max_chars=3000)
    assert "Practical Home Physician" in block
