"""The SPA's scripts are re-checked on every load, so an update never runs
with an old app.js (it opened /v1/conversations/undefined on 2026-12-01)."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from static_files import RevalidatedStaticFiles


def _client(tmp_path):
    (tmp_path / "app.js").write_text("export const v = 2;\n")
    app = FastAPI()
    app.mount("/static", RevalidatedStaticFiles(directory=str(tmp_path)), name="static")
    return TestClient(app)


def test_scripts_are_revalidated(tmp_path):
    r = _client(tmp_path).get("/static/app.js")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"


def test_unchanged_script_is_a_304(tmp_path):
    client = _client(tmp_path)
    etag = client.get("/static/app.js").headers["etag"]
    r = client.get("/static/app.js", headers={"If-None-Match": etag})
    assert r.status_code == 304
    assert r.headers["cache-control"] == "no-cache"
