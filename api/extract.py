"""Extract clean text from URLs, files, YouTube, PDFs."""
from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator, Optional

import httpx
from fastapi import UploadFile

from config import CFG

log = logging.getLogger("llm-api.extract")

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}


_LINE_HYPHEN = re.compile(r"(\w)-\n(\w)")
# A hyphen at a line end is kept as this mark until the whole book is read:
# only then can join_pages tell "medita-tion" from "earth-element".
LINE_END_HYPHEN = "\u00ad"            # soft hyphen
_MARKED = re.compile(rf"(\w+){LINE_END_HYPHEN}(\w+)")
_WORD = re.compile(r"\w+(?:-\w+)*")
_PARAGRAPH = re.compile(r"\n[ \t]*\n\s*")
_LINE_BREAK = re.compile(r"[ \t]*\n[ \t]*")
_SPACES = re.compile(r"[ \t]{2,}")


_SCAN_COVER = 0.8              # an image over this share of the page makes it a scan
_OCR_DPI_RANGE = (150, 600)    # the scan's own resolution, kept within this
_OCR_MAX_PIXELS = 40_000_000   # bigger renders are scaled down to this
_OCR_TIMEOUT_S = 120


def _ocr_available() -> bool:
    return CFG.ocr_enabled and shutil.which("tesseract") is not None


def _tesseract(png: bytes) -> str | None:
    """What Tesseract reads in one page image, or None if it fails. One
    thread per call: pages run in parallel instead."""
    try:
        r = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", CFG.ocr_lang, "--psm", "3"],
            input=png, capture_output=True, timeout=_OCR_TIMEOUT_S,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("tesseract failed: %s", e)
        return None
    if r.returncode != 0:
        log.warning("tesseract exited %s: %s", r.returncode,
                    r.stderr[-300:].decode("utf-8", errors="replace"))
        return None
    return r.stdout.decode("utf-8", errors="replace")


def _scan_dpi(page) -> float:
    """The resolution of the scan covering most of the page, or 0 if no image
    does (the page is not a scan). get_image_info, not get_image_rects: 0.4 ms
    a page against 79 ms, which kept a 1,214-page upload waiting 3 minutes
    just to be told it would run in the background."""
    import pymupdf

    area = abs(page.rect)
    dpi = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if abs(r & page.rect) >= _SCAN_COVER * area and r.width > 0:
            dpi = max(dpi, 72 * info["width"] / r.width)
    return dpi


def _scan_png(page) -> bytes | None:
    """The page drawn as a grayscale PNG at its scan's resolution, if one
    image covers most of it; None for any other page. Drawing the page, not
    copying the image out, handles rotation, masks and any colour space."""
    import pymupdf

    dpi = _scan_dpi(page)
    if not dpi:
        return None
    area = abs(page.rect)
    dpi = min(max(dpi, _OCR_DPI_RANGE[0]), _OCR_DPI_RANGE[1])
    pixels = area * (dpi / 72) ** 2
    if pixels > _OCR_MAX_PIXELS:
        dpi *= (_OCR_MAX_PIXELS / pixels) ** 0.5
    return page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY).tobytes("png")


def _clean(t: str) -> str:
    """Blank lines stay paragraph breaks (Tesseract writes them); the lines
    inside a paragraph are joined, a hyphen at a line end marked for
    join_pages."""
    paras = (_LINE_HYPHEN.sub(rf"\1{LINE_END_HYPHEN}\2", p) for p in _PARAGRAPH.split(t.replace("\f", "\n\n")))
    paras = (_SPACES.sub(" ", _LINE_BREAK.sub(" ", p)).strip() for p in paras)
    return "\n\n".join(p for p in paras if p)


def scanned_pages(raw: bytes) -> tuple[int, int]:
    """(pages, scanned pages) without drawing anything: fast on any size."""
    import pymupdf

    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        return len(doc), sum(1 for page in doc if _scan_dpi(page))


def needs_background(raw: bytes) -> bool:
    """True when Tesseract would read at least `ocr_job_pages` pages: about
    10 s and up, minutes for a book. Those uploads run as a background job
    (ingest_jobs) instead of holding the request open; a 1,214-page scan took
    22 min and its upload was cut off when the API was restarted."""
    if not raw.startswith(b"%PDF") or not _ocr_available():
        return False
    try:
        return scanned_pages(raw)[1] >= CFG.ocr_job_pages
    except Exception:
        return False                    # unreadable: the normal path reports it


def iter_pdf_pages(raw: bytes, *, skip: frozenset[int] = frozenset()) -> Iterator[tuple[int, str]]:
    """(page index, cleaned text) for every page not in `skip`, in order.
    What `pdf_text` joins; a background job saves each page as it comes and
    passes the saved ones as `skip` when it resumes."""
    import pymupdf

    ocr = _ocr_available()
    window = CFG.ocr_workers * 2       # pages drawn ahead: bounds memory
    read = 0
    with pymupdf.open(stream=raw, filetype="pdf") as doc, \
            ThreadPoolExecutor(CFG.ocr_workers) as pool:
        todo = [i for i in range(len(doc)) if i not in skip]
        for start in range(0, len(todo), window):
            batch = []
            for i in todo[start:start + window]:
                page = doc[i]
                png = _scan_png(page) if ocr else None
                batch.append((i, page.get_text("text"),
                              pool.submit(_tesseract, png) if png else None))
            for i, layer, job in batch:
                text = job.result() if job else None
                read += text is not None
                yield i, _clean(layer if text is None else text)
    if read:
        log.info("pdf: %d of %d pages read by tesseract", read, len(todo))


def _resolve_hyphens(text: str) -> str:
    """A word split by a hyphen at a line end is joined ("medita-tion"),
    unless the text elsewhere writes it with the hyphen more often than
    without. Joining them all wrote The Path of Purity's "earth-element"
    (65 times mid-line) as "earthelement" 17 times, which search for "earth
    element" missed. No dictionary: a compound the text never writes
    elsewhere is joined, like before."""
    if LINE_END_HYPHEN not in text:
        return text
    seen = Counter(w.lower() for w in _WORD.findall(_MARKED.sub(" ", text)))

    def resolve(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        hyphenated = seen[f"{a}-{b}".lower()]
        return f"{a}-{b}" if hyphenated > seen[(a + b).lower()] else a + b

    return _MARKED.sub(resolve, text).replace(LINE_END_HYPHEN, "")


def join_pages(pages: Iterable[str]) -> str:
    """The book's text from its cleaned pages (iter_pdf_pages), in order."""
    return _resolve_hyphens("\n\n".join(t for t in pages if t.strip()))


def pdf_text(raw: bytes) -> str:
    """Text of every page, words spaced. pypdf ran the words of scanned books
    together ("EczemaoftheEar"), so neither search nor embeddings could find
    them. PyMuPDF keeps the spaces.

    A scanned page is read again by Tesseract when it is installed: the old
    text layer of Studies in Islamic Mysticism read "Ṣúfís" as "Stiffs";
    Tesseract's Latin-script model read it "Şúfís" (Ş for Ṣ: it has no dotted
    letters). If Tesseract fails, the page keeps its text layer.

    Other pages are read in the order the PDF stores its text. `sort=True`
    orders blocks by their bottom edge and scrambled prose ("every night in
    iiff the house"), two-column pages and index entries; on two archive.org
    books it matched the archive's own text less well. What stored order
    loses: a table reads column by column, so a drug's dose is not beside its
    name. Lines inside a paragraph are joined and words hyphenated across
    lines rejoined (join_pages)."""
    return join_pages(t for _, t in iter_pdf_pages(raw))


def truncate(text: str, limit: int | None = None) -> tuple[str, bool]:
    """Cap text for a single chat prompt. Extractors keep the uncut text as
    `full_text` — memory must store that, not this."""
    limit = limit or CFG.context_char_limit
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    last_period = cut.rfind(". ")
    if last_period > limit * 0.8:
        cut = cut[:last_period + 1]
    return cut, True


async def _firecrawl(url: str) -> Optional[dict]:
    if not CFG.firecrawl_url:
        return None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{CFG.firecrawl_url}/v1/scrape",
                headers={
                    "Authorization": f"Bearer {CFG.firecrawl_api_key}",
                    "Content-Type": "application/json",
                },
                json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
            )
        if r.status_code != 200:
            return None
        data = r.json().get("data", {})
        text = data.get("markdown", "")
        if not text or len(text) < 100:
            return None
        meta = data.get("metadata", {})
        title = (meta.get("title") or meta.get("ogTitle") or url)[:200]
        return {"url": url, "title": title, "text": text,
                "source_type": "firecrawl", "char_count": len(text)}
    except Exception as e:
        log.warning("firecrawl failed for %s: %s", url, e)
        return None


async def _trafilatura(url: str) -> Optional[dict]:
    try:
        import trafilatura
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True,
                                     headers=_HEADERS) as client:
            r = await client.get(url)
            r.raise_for_status()
            # Raw bytes, not r.text: with no charset in Content-Type, httpx
            # decodes as UTF-8 and a page declaring windows-1252 in <meta>
            # comes out as "Today\ufffdFor". trafilatura reads the meta tag.
            html = r.content
        text = trafilatura.extract(html, include_comments=False,
                                   include_tables=True, no_fallback=False)
        if not text or len(text) < 100:
            return None
        meta = trafilatura.extract_metadata(html)
        title = (meta.title if meta and meta.title else url)[:200]
        return {"url": url, "title": title, "text": text,
                "source_type": "web", "char_count": len(text)}
    except httpx.HTTPStatusError as e:
        return {"url": url, "title": "", "text": "",
                "source_type": "web", "char_count": 0,
                "error": f"HTTP {e.response.status_code}"}
    except Exception as e:
        log.warning("trafilatura failed for %s: %s", url, e)
        return None


async def extract_url(url: str) -> dict:
    """Returns dict with text/title/url/source_type/truncated/char_count/error."""
    base = {"url": url, "title": "", "text": "", "source_type": "web",
            "truncated": False, "char_count": 0, "error": None}

    # YouTube
    yt = re.search(r"(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
    if yt:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            video_id = yt.group(1)
            tx = YouTubeTranscriptApi.get_transcript(video_id)
            raw = " ".join(t["text"] for t in tx)
            base["source_type"] = "youtube_transcript"
            base["title"] = f"YouTube video {video_id}"
            base["text"], base["truncated"] = truncate(raw)
            base["full_text"] = raw
            base["char_count"] = len(raw)
            return base
        except Exception as e:
            base["error"] = f"YouTube transcript unavailable: {e}"
            return base

    # Firecrawl → trafilatura
    result = await _firecrawl(url) or await _trafilatura(url)
    if not result:
        base["error"] = "Could not extract content (paywall, JS-rendered, or blocked)"
        return base
    if result.get("error"):
        base["error"] = result["error"]
        return base

    base["title"] = result["title"]
    base["text"], base["truncated"] = truncate(result["text"])
    base["full_text"] = result["text"]
    base["char_count"] = result["char_count"]
    base["source_type"] = result["source_type"]
    return base


async def extract_file(file: UploadFile) -> dict:
    filename = file.filename or "document"
    ext = Path(filename).suffix.lower()
    base = {"filename": filename, "title": filename, "text": "",
            "source_type": ext.lstrip("."), "truncated": False,
            "char_count": 0, "error": None}
    raw = await file.read()
    try:
        if ext in (".txt", ".md", ".csv", ".log", ".json", ".xml", ".html"):
            text = raw.decode("utf-8", errors="replace")
        elif ext == ".pdf":
            # A 1,200-page book takes about a second, or minutes when its
            # pages are scans read by Tesseract: keep it off the event loop.
            text = await asyncio.to_thread(pdf_text, raw)
            if not text:
                base["error"] = ("PDF appears scanned/image-only — no extractable text"
                                 + (", and OCR found none" if _ocr_available() else ""))
                return base
        elif ext == ".docx":
            import docx
            doc = docx.Document(io.BytesIO(raw))
            text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        elif ext == ".rtf":
            text = raw.decode("utf-8", errors="replace")
            text = re.sub(r"\\[a-z]+\d* ?", " ", text)
            text = re.sub(r"[{}\\]", "", text).strip()
        else:
            base["error"] = f"Unsupported file type: {ext}. Try txt/md/csv/pdf/docx/rtf"
            return base
        base["text"], base["truncated"] = truncate(text)
        base["full_text"] = text
        base["char_count"] = len(text)
    except Exception as e:
        base["error"] = f"Failed to extract file: {e}"
    return base
