"""Accents don't stop a match.

Re-read with Tesseract, Studies in Islamic Mysticism spells "Şúfís" and
"Abú Saʻíd" with their accents; a question typed as "sufis" must still find
them. Postgres folds the stored text (`f_unaccent` in the tsv column); these
pin the Python side: the search terms and the auto-recall word check.
"""
from __future__ import annotations

import memory as mem


def test_fold_strips_accents_and_dots():
    assert mem.fold("Ṣúfís Şúfí Șúfí Khurásán Níshápúr") == "Sufis Sufi Sufi Khurasan Nishapur"


def test_query_terms_are_folded():
    assert mem._query_terms("Where did the Ṣúfís of Khurásán meet?") == ["sufis", "khurasan", "meet"]


def test_term_hits_match_accented_text():
    assert mem._term_hits("He and other Şúfís met in Níshápúr", ["sufis", "nishapur"]) == {"sufis", "nishapur"}


def test_relevance_gate_keeps_an_accented_passage():
    chunk = {"score": 0.8, "title": "studies.pdf", "text": "other Şúfís were in the habit"}
    assert mem.filter_relevant([chunk], "how did the sufis meet", min_score=0.7) == [chunk]


def test_keyword_index_and_query_use_unaccent():
    import inspect
    assert "f_unaccent(coalesce(text" in inspect.getsource(mem._migrate)


def test_each_connection_searches_the_vector_index_wide_enough():
    # Studies in Islamic Mysticism sits apart from ~60,000 news chunks: at
    # pgvector's default ef_search of 40, "how did the sufis meet at night"
    # returned none of its passages; at 200 the top 10 matched an exact search.
    import asyncio
    import sys
    import types

    ran: list[str] = []

    class Cur:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def execute(self, sql, *a): ran.append(sql)

    class Conn:
        def cursor(self): return Cur()
        async def commit(self): pass

    async def register(conn): pass

    sys.modules.setdefault("pgvector", types.ModuleType("pgvector"))
    fake = types.ModuleType("pgvector.psycopg")
    fake.register_vector_async = register
    real = sys.modules.get("pgvector.psycopg")
    sys.modules["pgvector.psycopg"] = fake
    try:
        asyncio.run(mem._configure_conn(Conn()))
    finally:
        if real is None:
            sys.modules.pop("pgvector.psycopg", None)
        else:
            sys.modules["pgvector.psycopg"] = real
    assert f"SET hnsw.ef_search = {mem.CFG.hnsw_ef_search}" in ran
    assert mem.CFG.hnsw_ef_search >= 200
