"""The SPA's background uploads: what each job status says (needs node)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

UPLOADS = Path(__file__).resolve().parent.parent / "api" / "static" / "uploads.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")


def js(fn: str, arg):
    script = (f"import {{ {fn} }} from {json.dumps(UPLOADS.as_uri())};"
              f"process.stdout.write(JSON.stringify({fn}({json.dumps(arg)})));")
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", script],
                                     capture_output=True, text=True, check=True).stdout)


def test_progress_words():
    assert js("uploadLine", {"status": "queued", "pages_total": 1214}) == "Waiting to start · 1,214 scanned pages"
    assert js("uploadLine", {"status": "running", "pages_done": 0, "pages_total": 377}) == "Starting to read 377 pages"
    assert js("uploadLine", {"status": "running", "pages_done": 340, "pages_total": 1214}) == "Reading page 340 of 1,214"


def test_finished_words():
    assert js("uploadLine", {"status": "done", "kind": "library"}) == "Saved to the library"
    assert js("uploadLine", {"status": "done", "kind": "chat"}) == "Ready: the chat is open in your list"
    assert js("uploadLine", {"status": "failed", "error": "storing failed: x"}) == "Failed: storing failed: x"
    assert js("uploadLine", {"status": "cancelled"}) == "Cancelled"


def test_time_estimate():
    assert js("minutesFor", 1214) == "about 22 minutes"
    assert js("minutesFor", 20) == "under a minute"
    assert js("minutesFor", 60) == "about a minute"


def test_started_says_where_it_will_be():
    lib = js("startedText", {"filename": "b.pdf", "pages_total": 377, "kind": "library"})
    assert lib.startswith("Reading 377 scanned pages of “b.pdf” in the background (about 7 minutes).")
    assert lib.endswith("It will appear in the library when it's ready.")
    assert js("startedText", {"filename": "c.pdf", "pages_total": 30, "kind": "chat"}).endswith(
        "The chat opens when it's ready.")
