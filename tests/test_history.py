"""Scan history, client ownership, rate limiting and request logging (backend)."""

import io
import json
import logging
import uuid

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fakes import FakePredictor
from labellens.api.main import create_app
from labellens.api.ratelimit import TokenBucketLimiter
from labellens.api.service import Analyzer
from test_api import fake_scan

ALICE, BOB = str(uuid.uuid4()), str(uuid.uuid4())


def make_client(limiter=None) -> TestClient:
    analyzer = Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan)
    return TestClient(create_app(analyzer, database_url="sqlite://", limiter=limiter))


def png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buf, format="PNG")
    return buf.getvalue()


def analyze(c: TestClient, text: str, client: str | None = ALICE) -> dict:
    headers = {"X-Client-Id": client} if client else {}
    return c.post("/analyze", json={"text": text}, headers=headers).json()


@pytest.fixture()
def c():
    with make_client() as client:
        yield client


# --- history ---------------------------------------------------------------------


def test_results_are_saved_only_when_a_client_id_is_sent(c):
    assert analyze(c, "sugar, salt", client=None)["scan_id"] is None
    saved = analyze(c, "sugar, salt")
    assert uuid.UUID(saved["scan_id"])
    page = c.get("/scans", headers={"X-Client-Id": ALICE}).json()
    assert page["total"] == 1 and page["items"][0]["id"] == saved["scan_id"]


def test_history_lists_newest_first_with_paging(c):
    ids = [analyze(c, f"sugar, salt, item {i}")["scan_id"] for i in range(5)]
    first = c.get("/scans?limit=2", headers={"X-Client-Id": ALICE}).json()
    second = c.get("/scans?limit=2&offset=2", headers={"X-Client-Id": ALICE}).json()
    assert first["total"] == 5
    assert [s["id"] for s in first["items"] + second["items"]] == ids[::-1][:4]
    assert first["items"][0]["preview"].startswith("sugar, salt, item 4")


def test_times_are_sent_with_their_timezone(c):
    from datetime import datetime, timezone

    analyze(c, "sugar, salt")
    created = c.get("/scans", headers={"X-Client-Id": ALICE}).json()["items"][0]["created_at"]
    parsed = datetime.fromisoformat(created)
    assert parsed.utcoffset() is not None                      # not a bare local-looking time
    assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 60


def test_photo_scans_are_saved_as_photos(c):
    body = c.post("/scan", files={"image": ("label.png", png(), "image/png")}, headers={"X-Client-Id": ALICE}).json()
    item = c.get("/scans", headers={"X-Client-Id": ALICE}).json()["items"][0]
    assert item["id"] == body["scan_id"] and item["kind"] == "photo" and item["nova_group"] == 4


def test_unreadable_results_are_not_saved(c):
    c.post("/analyze", json={"text": "   "}, headers={"X-Client-Id": ALICE})
    assert c.get("/scans", headers={"X-Client-Id": ALICE}).json()["total"] == 0


def test_a_past_scan_returns_the_full_result(c):
    saved = analyze(c, "sugar, emulsifier (e322), salt")
    detail = c.get(f"/scans/{saved['scan_id']}", headers={"X-Client-Id": ALICE}).json()
    assert detail["result"]["nova"] == saved["nova"]
    assert detail["result"]["ingredients"] == saved["ingredients"]
    assert detail["result"]["scan_id"] == saved["scan_id"]


def test_rename_and_delete(c):
    scan_id = analyze(c, "sugar, salt")["scan_id"]
    h = {"X-Client-Id": ALICE}
    assert c.patch(f"/scans/{scan_id}", json={"name": "  Choco bar  "}, headers=h).json()["name"] == "Choco bar"
    assert c.patch(f"/scans/{scan_id}", json={"name": ""}, headers=h).json()["name"] is None
    assert c.delete(f"/scans/{scan_id}", headers=h).status_code == 204
    assert c.get(f"/scans/{scan_id}", headers=h).status_code == 404
    assert c.get("/scans", headers=h).json()["total"] == 0


def test_clients_cannot_see_or_change_each_others_scans(c):
    scan_id = analyze(c, "sugar, salt", client=ALICE)["scan_id"]
    bob = {"X-Client-Id": BOB}
    assert c.get("/scans", headers=bob).json()["total"] == 0
    # 404, not 403: a stranger cannot even learn that the id exists.
    assert c.get(f"/scans/{scan_id}", headers=bob).status_code == 404
    assert c.patch(f"/scans/{scan_id}", json={"name": "x"}, headers=bob).status_code == 404
    assert c.delete(f"/scans/{scan_id}", headers=bob).status_code == 404
    assert c.get(f"/scans/{scan_id}", headers={"X-Client-Id": ALICE}).status_code == 200


@pytest.mark.parametrize("headers, status", [({}, 400), ({"X-Client-Id": "not-a-uuid"}, 400)])
def test_history_needs_a_valid_client_id(c, headers, status):
    assert c.get("/scans", headers=headers).status_code == status


def test_page_size_is_bounded(c):
    h = {"X-Client-Id": ALICE}
    assert c.get("/scans?limit=0", headers=h).status_code == 422
    assert c.get("/scans?limit=101", headers=h).status_code == 422
    assert c.get("/scans?offset=-1", headers=h).status_code == 422


def test_name_length_is_bounded(c):
    scan_id = analyze(c, "sugar, salt")["scan_id"]
    r = c.patch(f"/scans/{scan_id}", json={"name": "x" * 121}, headers={"X-Client-Id": ALICE})
    assert r.status_code == 422


def test_history_survives_a_restart(tmp_path):
    url = f"sqlite:///{(tmp_path / 'history.db').as_posix()}"
    analyzer = Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan)
    with TestClient(create_app(analyzer, database_url=url)) as first:
        scan_id = analyze(first, "sugar, salt")["scan_id"]
    with TestClient(create_app(analyzer, database_url=url)) as second:   # a new app on the same file
        assert second.get(f"/scans/{scan_id}", headers={"X-Client-Id": ALICE}).status_code == 200


# --- rate limiting -----------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_token_bucket_allows_a_burst_then_refills():
    clock = FakeClock()
    limiter = TokenBucketLimiter(per_minute=60, burst=3, clock=clock)   # 1 token per second
    assert [limiter.take("a") for _ in range(3)] == [0, 0, 0]
    assert limiter.take("a") == pytest.approx(1.0)          # empty: wait one second
    assert limiter.take("b") == 0                            # other clients are unaffected
    clock.now += 1.0
    assert limiter.take("a") == 0                            # one token refilled
    clock.now += 100
    assert [limiter.take("a") for _ in range(4)][:3] == [0, 0, 0]   # refills only up to the burst size


def test_token_bucket_forgets_idle_clients():
    clock = FakeClock()
    limiter = TokenBucketLimiter(per_minute=60, burst=1, clock=clock, forget_after=10)
    limiter.take("a")
    clock.now += 11
    limiter.take("b")                                        # triggers the clean-up
    assert "a" not in limiter._buckets


def test_api_answers_429_with_retry_after():
    limiter = TokenBucketLimiter(per_minute=6, burst=2, clock=FakeClock())   # one token per 10 s
    with make_client(limiter) as c:
        h = {"X-Client-Id": ALICE}
        codes = [c.post("/analyze", json={"text": "sugar"}, headers=h).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = c.post("/analyze", json={"text": "sugar"}, headers=h)
        assert r.headers["Retry-After"] == "10"
        # Another client still gets through; history reads are not limited.
        assert c.post("/analyze", json={"text": "sugar"}, headers={"X-Client-Id": BOB}).status_code == 200
        assert c.get("/scans", headers=h).status_code == 200


# --- request logging ---------------------------------------------------------------


def test_every_request_is_logged_as_json_with_an_id(c, caplog):
    logger = logging.getLogger("labellens.access")
    logger.propagate = True                                   # let pytest's caplog see it
    try:
        with caplog.at_level(logging.INFO, logger="labellens.access"):
            r = c.post("/analyze", json={"text": "sugar, salt"}, headers={"X-Client-Id": ALICE})
    finally:
        logger.propagate = False
    line = json.loads(caplog.records[-1].getMessage())
    assert line["path"] == "/analyze" and line["status"] == 200 and line["duration_ms"] >= 0
    assert line["request_id"] == r.headers["X-Request-ID"]
    assert "sugar" not in caplog.text and ALICE not in caplog.text   # no ingredient text or client ids in logs


def test_a_valid_incoming_request_id_is_kept(c):
    r = c.get("/health", headers={"X-Request-ID": "abc123def456"})
    assert r.headers["X-Request-ID"] == "abc123def456"
    r = c.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["X-Request-ID"] != "bad id with spaces"
