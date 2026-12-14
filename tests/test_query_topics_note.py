"""The QUERY TOPICS note above library results: subject words only, never repeated.

Asked "What is the book in the library about physician treatments for illness.
The name", the answer opened: "Your library does not contain a single document
covering all your query topics ('book', 'physician', 'treatments', 'illness',
'name') … 'book' is only in [L4] and 'physician' is only in [L1]." The note
exists for connection questions ("what does X have to do with Y"); it counted
the words of the request ("book", "name") as topics, ignored that the block's
title was "Practical Home Physician", and the model read it out to the user.
"""
from __future__ import annotations

import chat
import memory as mem

QUESTION = "What is the book in the library about physician treatments for illness. The name"


def _chunk(text, title="t"):
    return {"text": text, "title": title, "source_type": "pdf", "identifier": title,
            "timestamp": "", "score": 0.7}


def _topics_line(block: str) -> str:
    return next(line for line in block.splitlines() if line.startswith("QUERY TOPICS"))


def test_words_of_the_request_are_not_topics():
    block = mem.build_context_block([_chunk("Treatment of illness.")], query=QUESTION)
    assert _topics_line(block).endswith("physician, treatments, illness")
    for word in ("book", "name", "title", "author", "which"):
        assert mem.subject_terms(f"which {word} is about eczema and gout") == ["eczema", "gout"]


def test_a_block_whose_title_names_a_topic_covers_it():
    book = _chunk("Simple treatments for every illness of the household.",
                  title="Practical Home Physician (practicalhomephy00lyma.pdf)")
    block = mem.build_context_block([book], query=QUESTION)
    assert "All topics present in: [L1]" in block
    assert "NONE" not in block


def test_the_note_says_it_is_not_for_the_answer():
    block = mem.build_context_block([_chunk("Treatment of illness.")], query=QUESTION)
    assert "never mention" in _topics_line(block).lower()
    assert "never quote or mention the notice" in chat._library_block_prompt(block, primary=True).lower()


def test_connection_questions_still_get_the_full_note():
    trump = _chunk("Trump signed the order.", title="Trump signs trade order")
    masons = _chunk("The lodge was founded in 1717.", title="A history of the Freemasons")
    block = mem.build_context_block(
        [trump, masons], query="What does Trump have to do with the Freemasons?")
    assert _topics_line(block).endswith("trump, freemasons")
    assert "All topics present in: NONE" in block
    assert "'trump' only in: [L1]" in block
    assert "'freemasons' only in: [L2]" in block


def test_one_subject_word_gets_no_note():
    block = mem.build_context_block([_chunk("Eczema is treated with zinc.")],
                                    query="which book is about eczema")
    assert "QUERY TOPICS" not in block


def test_retrieval_terms_are_unchanged():
    # The relevance gate and keyword search still use every query term.
    assert "book" in mem._query_terms(QUESTION)
