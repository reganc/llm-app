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
