"""Tests for the integration-only Groq guard and the evidence check (no network, no Groq)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app import integration_guard as guard
from backend.app import integration_main as im
from backend.app.config import settings

TOKEN = "t" * 48
SAMPLE = Path(__file__).resolve().parents[2] / "sample_documents" / "attention_and_transformers.pdf"
DOC_ID = "cd" * 32

DAILY_BODY = json.dumps({"error": {
    "message": "Rate limit reached for model `qwen/qwen3.8-27b` on requests per day (RPD): Limit 100, Used 100, "
               "Requested 1. Please try again in 14h9m36s.",
    "type": "requests", "code": "rate_limit_exceeded"}})
MINUTE_BODY = json.dumps({"error": {
    "message": "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7990. Please try again in 0.01s.",
    "type": "tokens", "code": "rate_limit_exceeded"}})
OK_BODY = json.dumps({
    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{\"ok\": true}"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
})
HEADERS = {"x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "41",
           "x-ratelimit-reset-requests": "14h9m36s", "x-ratelimit-limit-tokens": "8000",
           "x-ratelimit-remaining-tokens": "7990", "x-ratelimit-reset-tokens": "75ms"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("GENQUIZ_SERVICE_TOKEN", TOKEN)
    guard._reset_for_tests()
    yield
    guard._reset_for_tests()


@pytest.fixture
def fake_groq(monkeypatch):
    """Route the guarded Groq client to an in-memory transport; count requests."""
    calls = {"n": 0, "responses": []}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        status, body = calls["responses"].pop(0) if calls["responses"] else (200, OK_BODY)
        return httpx.Response(status, headers={**HEADERS, "content-type": "application/json"}, content=body)

    guard.install()
    client = httpx.Client(transport=httpx.MockTransport(handler), event_hooks={"response": [guard.on_response]})
    monkeypatch.setattr(guard, "_shared_http", client)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key")
    import llm_service
    monkeypatch.setattr(llm_service.time, "sleep", lambda s: None)
    return calls


def _llm():
    from llm_service import LLMService
    return LLMService(provider="groq")


def test_parse_and_format_durations():
    assert guard.parse_duration_s("14h9m36s") == 14 * 3600 + 9 * 60 + 36
    assert guard.parse_duration_s("7m32.5s") == 452.5
    assert guard.parse_duration_s("450ms") == 0.45
    assert guard.parse_duration_s("2.5") == 2.5
    assert guard.parse_duration_s("soon") is None
    assert guard.format_wait(50976) == "14h9m"
    assert guard.format_wait(452) == "7m32s"


def test_headers_recorded_and_snapshot_has_no_secrets():
    guard.record_response(200, httpx.Headers(HEADERS))
    snap = guard.quota_snapshot()
    assert snap["requests_remaining_today"] == 41
    assert snap["requests_limit_per_day"] == 100
    assert snap["tokens_limit_per_minute"] == 8000
    assert snap["daily_limit_reached"] is False
    assert not any("key" in k.lower() for k in snap)


def test_daily_429_is_sent_once_and_later_calls_skip_groq(fake_groq):
    fake_groq["responses"] = [(429, DAILY_BODY)]
    parsed, err = _llm().generate_json("sys", "user", max_tokens=50)
    assert parsed is None
    assert fake_groq["n"] == 1, "no SDK retry and no GenQuiz retry against a daily cap"
    assert "daily limit (requests per day)" in err and "try again in 14h9m" in err
    assert "Rate limit reached" in err  # Academix recognises this as a rate limit
    parsed, err2 = _llm().generate_json("sys", "user", max_tokens=50)
    assert parsed is None and fake_groq["n"] == 1, "blocked calls must not reach Groq"
    assert guard.quota_snapshot()["daily_limit_reached"] is True


def test_minute_429_waits_as_told_then_succeeds(fake_groq, monkeypatch):
    slept = []
    monkeypatch.setattr(guard.time, "sleep", slept.append)
    fake_groq["responses"] = [(429, MINUTE_BODY), (200, OK_BODY)]
    parsed, err = _llm().generate_json("sys", "user", max_tokens=50)
    assert err is None and parsed == {"ok": True}
    assert fake_groq["n"] == 2, "one retry after the stated wait; no SDK retries on top"
    assert slept and slept[0] >= 0.5


OTPM_TOO_LARGE = json.dumps({"error": {
    "message": "Request too large for model `qwen/qwen3.8-27b` in organization `org_x` on output tokens per minute (OTPM): "
               "Limit 1000, Requested 1200. The request's expected output tokens exceed the enforced limit; reduce max_tokens.",
    "type": "tokens", "code": "rate_limit_exceeded"}})


def test_otpm_too_large_clamps_max_tokens(fake_groq):
    seen = []
    real = fake_groq

    def record(request):
        seen.append(json.loads(request.content)["max_tokens"])
    # Wrap the transport handler to capture request bodies.
    client = guard._shared_http
    client._transport = httpx.MockTransport(lambda req: (record(req), _respond(real))[1])
    real["responses"] = [(429, OTPM_TOO_LARGE), (200, OK_BODY)]
    parsed, err = _llm().generate_json("sys", "user", max_tokens=1200)
    assert err is None and parsed == {"ok": True}
    assert seen[0] == 1200 and seen[1] <= 1000
    # Later calls start clamped.
    _llm().generate_json("sys", "user", max_tokens=1200)
    assert seen[-1] <= 1000


def _respond(calls):
    calls["n"] += 1
    status, body = calls["responses"].pop(0) if calls["responses"] else (200, OK_BODY)
    return httpx.Response(status, headers={**HEADERS, "content-type": "application/json"}, content=body)


def test_long_minute_wait_is_not_slept_inside_the_guard(monkeypatch):
    slept = []

    class E:
        class response:
            text = "Rate limit reached on tokens per minute (TPM). Please try again in 3m5s."
    assert guard._retry_per_minute(E(), sleep=slept.append) is False and not slept


def test_pacing_waits_only_when_budget_known_too_small():
    waits = []
    guard.record_response(200, httpx.Headers({**HEADERS, "x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "2s"}))
    waited = guard._pace({"messages": [{"content": "x" * 4000}], "max_tokens": 500}, sleep=waits.append)
    assert waits and 1.5 < waits[0] <= 2.3 and waited == waits[0]
    waits.clear()
    guard.record_response(200, httpx.Headers({**HEADERS, "x-ratelimit-remaining-tokens": "7000", "x-ratelimit-reset-tokens": "2s"}))
    assert guard._pace({"messages": [{"content": "short"}], "max_tokens": 500}, sleep=waits.append) == 0 and not waits


# ---------------------------------------------------------------- evidence check
PAGES = [
    {"page": 1, "text": "Cybersquatting means registering, selling or using a domain name with the intent of profiting "
                        "from the goodwill of someone else's trademark."},
    {"page": 2, "text": "Airsnort: This tool is very easy and is usually used to sniff and crack WEP keys. "
                        "CowPatty: This tool is used as a brute force tool for cracking WPA-PSK."},
]


def test_evidence_exact_close_and_not_found():
    ok = im.check_evidence(PAGES, "Airsnort: This tool is very easy and is usually used to sniff and crack WEP keys", 2)
    assert ok["match"] == "exact" and ok["pages"] == [2] and ok["page_ok"] is True
    wrong_page = im.check_evidence(PAGES, "CowPatty: This tool is used as a brute force tool for cracking WPA-PSK.", 1)
    assert wrong_page["match"] == "exact" and wrong_page["page_ok"] is False
    # One extraction glitch (doubled word) still counts as close.
    close = im.check_evidence(PAGES, "registering, selling or using a domain name with the intent of profiting from the "
                                     "goodwill of someone else's else's trademark", 1)
    assert close["match"] == "close" and close["page_ok"] is True
    # The real Q6 misquote ("business name ... intension of profuring") is not in the PDF.
    bad = im.check_evidence(PAGES, "Cybersquatting means registering, business name with the intension of profuring "
                                   "from the goodwill of someone else's trademark.", 5)
    assert bad["match"] == "not_found" and bad["pages"] == [] and bad["page_ok"] is None
    assert im.check_evidence(PAGES, "", 1)["match"] == "missing"


async def test_evidence_endpoint_on_real_pdf():
    dest = settings.uploads_dir / f"{DOC_ID}.pdf"
    shutil.copyfile(SAMPLE, dest)
    try:
        from pdf_processor import extract_text_from_pdf
        page1 = extract_text_from_pdf(str(dest), max_chars=2_000_000)["page_texts"][0]["text"]
        quote = " ".join(page1.split()[5:20])
        async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as c:
            r = await c.post("/api/integration/evidence/check", headers={"X-Service-Token": TOKEN},
                             json={"document_id": DOC_ID, "items": [{"evidence": quote, "page": 1},
                                                                    {"evidence": "zebra quantum marmalade orbit nine", "page": 1}]})
            bad = await c.post("/api/integration/evidence/check", headers={"X-Service-Token": TOKEN},
                               json={"document_id": "../etc", "items": [{"evidence": "x"}]})
        assert r.status_code == 200
        res = r.json()["results"]
        assert res[0]["match"] == "exact" and res[0]["page_ok"] is True
        assert res[1]["match"] == "not_found"
        assert bad.status_code == 422
    finally:
        dest.unlink(missing_ok=True)


async def test_providers_report_quota_without_calling_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key")
    guard.record_response(200, httpx.Headers(HEADERS))
    async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as c:
        r = await c.get("/api/integration/providers", headers={"X-Service-Token": TOKEN})
    assert r.status_code == 200
    groq = r.json()["providers"]["groq"]
    if groq["available"]:
        assert groq["quota"]["requests_remaining_today"] == 41
    assert "gsk_" not in r.text
