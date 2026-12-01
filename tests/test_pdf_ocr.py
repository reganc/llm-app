"""Scanned PDFs are read again with Tesseract.

Studies in Islamic Mysticism came with a 2005 text layer that read "Ṣúfís" as
"Stiffs" and "Abú Saʻíd" as "Abii Sa'fd". Tesseract's Latin-script model read
both right on the four pages compared. A page counts as a scan when one image
covers most of it; other pages keep their own text. Tesseract itself is
stubbed, except in the last test, which runs it when it is installed.
"""
from __future__ import annotations

import asyncio
import io
import shutil

import pymupdf
import pytest
from fastapi import UploadFile

import extract


def _scan_page(doc, *, text_layer: str = "", image_fraction: float = 1.0, words: str = "scan"):
    """A page with an image over `image_fraction` of it, and optionally the
    invisible text an old OCR pass left on top."""
    page = doc.new_page(width=300, height=400)
    src = pymupdf.open()
    sp = src.new_page(width=300, height=400)
    sp.insert_text((40, 100), words, fontsize=14)
    pix = sp.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    w, h = 300 * image_fraction, 400 * image_fraction
    page.insert_image(pymupdf.Rect(0, 0, w, h), pixmap=pix)
    if text_layer:
        page.insert_text((40, 100), text_layer, fontsize=14, render_mode=3)
    return page


@pytest.fixture
def ocr(monkeypatch):
    """Tesseract stub: records the images it was given, answers per call."""
    calls: list[bytes] = []
    answers: list[str | None] = []

    def fake(png: bytes) -> str | None:
        calls.append(png)
        return answers.pop(0) if answers else f"page {len(calls)}"

    monkeypatch.setattr(extract, "_ocr_available", lambda: True)
    monkeypatch.setattr(extract, "_tesseract", fake)
    return calls, answers


def test_a_scanned_page_is_read_by_tesseract_not_its_old_text_layer(ocr):
    calls, answers = ocr
    answers.append("other Şúfís were in the habit\n")
    doc = pymupdf.open()
    _scan_page(doc, text_layer="other Stiffs were in the habit")
    assert extract.pdf_text(doc.tobytes()) == "other Şúfís were in the habit"
    assert calls and calls[0][:8] == b"\x89PNG\r\n\x1a\n"


def test_a_page_with_a_small_picture_keeps_its_own_text(ocr):
    calls, _ = ocr
    doc = pymupdf.open()
    page = _scan_page(doc, image_fraction=0.3)
    page.insert_text((40, 300), "A typed page with a logo.", fontsize=11)
    assert extract.pdf_text(doc.tobytes()) == "A typed page with a logo."
    assert calls == []


def test_ocr_failure_falls_back_to_the_text_layer(ocr):
    _, answers = ocr
    answers.append(None)
    doc = pymupdf.open()
    _scan_page(doc, text_layer="other Stiffs were in the habit")
    assert extract.pdf_text(doc.tobytes()) == "other Stiffs were in the habit"


def test_without_tesseract_the_text_layer_is_used(monkeypatch):
    monkeypatch.setattr(extract, "_ocr_available", lambda: False)
    monkeypatch.setattr(extract, "_tesseract", lambda png: pytest.fail("ran tesseract"))
    doc = pymupdf.open()
    _scan_page(doc, text_layer="old text layer")
    assert extract.pdf_text(doc.tobytes()) == "old text layer"


def test_pages_keep_their_order_and_paragraphs(ocr):
    _, answers = ocr
    answers.extend([f"Page {i} first para-\ngraph line\nnext line.\n\nSecond.\n\f" for i in range(12)])
    doc = pymupdf.open()
    for _ in range(12):
        _scan_page(doc)
    pages = extract.pdf_text(doc.tobytes()).split("\n\n")
    assert pages[:4] == ["Page 0 first paragraph line next line.", "Second.",
                         "Page 1 first paragraph line next line.", "Second."]
    assert len(pages) == 24


def test_an_image_only_pdf_is_no_longer_an_error(ocr):
    _, answers = ocr
    answers.append("Recovered by OCR.")
    doc = pymupdf.open()
    _scan_page(doc)
    upload = UploadFile(io.BytesIO(doc.tobytes()), filename="scan.pdf")
    out = asyncio.run(extract.extract_file(upload))
    assert out["error"] is None
    assert out["full_text"] == "Recovered by OCR."


def test_a_blank_scanned_page_is_dropped(ocr):
    _, answers = ocr
    answers.extend(["First.", "  \n\f", "Third."])
    doc = pymupdf.open()
    for _ in range(3):
        _scan_page(doc)
    assert extract.pdf_text(doc.tobytes()) == "First.\n\nThird."


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_real_tesseract_reads_a_scan():
    doc = pymupdf.open()
    _scan_page(doc, words="The Sufis met every night", text_layer="Stiffs")
    text = extract.pdf_text(doc.tobytes())
    assert "Sufis met every night" in text
    assert "Stiffs" not in text


def test_a_compound_split_across_lines_keeps_its_hyphen(ocr):
    """The Path of Purity's "earth-element" was stored as "earthelement"
    where a line broke inside it."""
    _, answers = ocr
    answers.extend(["The earth-element is hard.",
                    "Of the earth-\nelement and the water-element. A medita-\ntion on it."])
    doc = pymupdf.open()
    _scan_page(doc)
    _scan_page(doc)
    text = extract.pdf_text(doc.tobytes())
    assert text == ("The earth-element is hard.\n\n"
                    "Of the earth-element and the water-element. A meditation on it.")
    assert extract.LINE_END_HYPHEN not in text


def test_a_split_word_joins_when_the_text_writes_it_joined_more_often():
    pages = [extract._clean(t) for t in
             ("A well-known saying, wellknown and wellknown again.", "It was well-\nknown.")]
    assert extract.join_pages(pages).endswith("It was wellknown.")


def test_a_split_word_never_seen_elsewhere_is_joined():
    pages = [extract._clean("Self-\ncontrol and medita-\ntion.")]
    assert extract.join_pages(pages) == "Selfcontrol and meditation."
