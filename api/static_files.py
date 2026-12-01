"""The SPA's scripts and styles, always checked with the server before use.

Without a Cache-Control header browsers cache files heuristically (for a share
of their age since Last-Modified), so after an update a tab can run the new
index.html with an old app.js. On 2026-12-01 an old app.js got the new 202
"reading in the background" reply to an upload, opened
/v1/conversations/undefined and showed an error while the job ran fine.
"no-cache" keeps the copy but asks each time; an unchanged file is a 304.
"""
from __future__ import annotations

from fastapi.staticfiles import StaticFiles


class RevalidatedStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response
