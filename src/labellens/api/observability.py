"""Request logging: one JSON line per request.

    {"event": "request", "request_id": "3f9c...", "method": "POST", "path": "/scan",
     "status": 200, "duration_ms": 1103.4}

JSON lines can be searched and graphed by log tools without parsing free text.
Each request gets an id, returned in the X-Request-ID response header (or taken
from the request, if a proxy in front already set one), so a user's error
report can be matched to its log line.

Deliberately not logged: ingredient text, photos and client ids. Logs are kept
longer and seen by more people than the data itself.
"""

from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import FastAPI, Request

logger = logging.getLogger("labellens.access")


def configure_logging() -> None:
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def add_request_logging(app: FastAPI) -> None:
    configure_logging()

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        # Accept a well-formed id from upstream; otherwise make one.
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if 8 <= len(incoming) <= 64 and incoming.replace("-", "").isalnum() else uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            # In `finally`, so a request that crashed is logged too (as 500).
            if not request.url.path.startswith("/assets/"):  # skip the web app's static files
                logger.info(json.dumps({
                    "event": "request", "request_id": request_id, "method": request.method,
                    "path": request.url.path, "status": status,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                }))
