"""PDF text keeps its word spaces.

pypdf read the archive.org scan of The Practical Home Physician (85 MB,
1,214 pages) as "mayevenproceedtoeczemaor", so a search for "eczema" found
none of its treatment pages. These PDFs are built here with PyMuPDF, one word
per text span the way OCR layers place them.
"""
from __future__ import annotations

import asyncio
import io

import pymupdf
from fastapi import UploadFile

import extract


def _pdf(lines_per_page: list[list[str]]) -> bytes:
    doc = pymupdf.open()
    for lines in lines_per_page:
        page = doc.new_page()
        y = 72
        for line in lines:
            x = 72
            for word in line.split(" "):       # one span per word, like an OCR layer
                page.insert_text((x, y), word, fontsize=11)
                x += pymupdf.get_text_length(word, fontsize=11) + 4
            y += 16
    out = doc.tobytes()
    doc.close()
    return out


def test_words_keep_their_spaces():
    text = extract.pdf_text(_pdf([["may even proceed to eczema or salt rheum."]]))
    assert "may even proceed to eczema or salt rheum." in text


def test_lines_of_a_paragraph_are_joined_and_hyphens_rejoined():
    text = extract.pdf_text(_pdf([["The ointment should be ap-", "plied morning and night."]]))
    assert text == "The ointment should be applied morning and night."


def test_a_small_raised_word_stays_where_it_is_on_the_line():
    # Studies in Islamic Mysticism p.3: OCR read "Ṣúfí" as a small "iiff" set
    # a little high at the end of "Whenever a strange". PyMuPDF's sort put it
    # at the start of the line, so the text read "every night in iiff the house".
    doc = pymupdf.open()
    page = doc.new_page()
    x = 72
    for word in "the house of one. Whenever a strange".split(" "):
        page.insert_text((x, 100), word, fontsize=11)
        x += pymupdf.get_text_length(word, fontsize=11) + 4
    page.insert_text((x + 8, 98), "Sufi", fontsize=5)
    page.insert_text((72, 116), "arrived in the town.", fontsize=11)
    text = extract.pdf_text(doc.tobytes())
    assert text == "the house of one. Whenever a strange Sufi arrived in the town."


def test_two_columns_are_read_one_after_the_other():
    # The Practical Home Physician p.305: sorted, a right-column heading landed
    # inside a left-column sentence ("a variable time. OR Vomiting of Blood").
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "the expectoration being", fontsize=11)
    page.insert_text((72, 116), "streaked for a variable time.", fontsize=11)
    page.insert_text((320, 108), "Bleeding from the Stomach.", fontsize=11)
    page.insert_text((320, 124), "Is usually a result of", fontsize=11)
    assert extract.pdf_text(doc.tobytes()) == (
        "the expectoration being streaked for a variable time. "
        "Bleeding from the Stomach. Is usually a result of")


def test_pages_are_separate_paragraphs_and_blank_pages_dropped():
    text = extract.pdf_text(_pdf([["First page."], [], ["Third page."]]))
    assert text == "First page.\n\nThird page."


def test_extract_file_keeps_the_whole_book_for_the_library():
    pages = [[f"Page {i} mentions eczema treatment with sulphur ointment."] for i in range(400)]
    upload = UploadFile(io.BytesIO(_pdf(pages)), filename="book.pdf")
    out = asyncio.run(extract.extract_file(upload))
    assert out["error"] is None
    assert out["truncated"] is True                     # the chat prompt gets the start
    assert out["full_text"].count("eczema treatment") == 400   # the library gets it all
    assert out["char_count"] == len(out["full_text"])


def test_image_only_pdf_is_reported():
    doc = pymupdf.open()
    doc.new_page()
    upload = UploadFile(io.BytesIO(doc.tobytes()), filename="scan.pdf")
    out = asyncio.run(extract.extract_file(upload))
    assert "no extractable text" in out["error"]
