"""
integration_guard.py — Groq request guard for the Academix integration service only.

Installed by integration_main at import time. It changes behaviour inside the integration
process only: no GenQuiz source file is edited, and the standalone GenQuiz app and
Streamlit UI are unaffected.

What it does (measured problem: rate-limited calls were retried at several layers, and
retries against a *daily* cap can never succeed):

  L2  The Groq SDK's own hidden retries are disabled (max_retries=0). GenQuiz's
      LLMService loop already retries per-minute limits, honouring "try again in Ns".
  L3  A daily limit (requests/tokens per day) is recognised from Groq's 429 body. The
      request fails at once, and later calls fail without contacting Groq until the
      reset time, with a message that says when to try again.
  L5  Groq's x-ratelimit-* response headers are recorded. Before a call, if the
      per-minute token budget is known to be too small and resets within 60 s, the call
      waits for the reset instead of sending a request that would be refused.
  L6  quota_snapshot() exposes the last observed limits (no secrets) for the
      providers endpoint.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, Optional

_log = logging.getLogger("genquiz.integration_guard")
_lock = threading.Lock()
_state: Dict[str, Any] = {
    "observed_at": None,
    "requests_limit": None,       # per day (Groq: x-ratelimit-limit-requests)
    "requests_remaining": None,
    "requests_reset_s": None,
    "tokens_limit": None,         # per minute (Groq: x-ratelimit-limit-tokens)
    "tokens_remaining": None,
    "tokens_reset_s": None,
    "daily_block_until": None,    # epoch seconds while a daily limit is exhausted
    "daily_block_reason": None,
    "otpm_limit": None,           # output tokens per minute, learned from Groq 429/413 bodies
}

_DAILY_RE = re.compile(r"per day|\bRPD\b|\bTPD\b|daily", re.IGNORECASE)
_PER_MINUTE_RE = re.compile(r"per minute|\b(?:RPM|TPM|OTPM)\b", re.IGNORECASE)
_OTPM_LIMIT_RE = re.compile(r"output tokens per minute \(OTPM\):\s*Limit\s+(\d+)", re.IGNORECASE)
_TOO_LARGE_RE = re.compile(r"request too large|expected output tokens exceed", re.IGNORECASE)
_MAX_MINUTE_WAIT_S = 65.0
_MAX_PACING_WAIT_S = 60.0


class QuotaExhausted(BaseException):
    """
    Raised inside a Groq call when a daily limit is exhausted. Deliberately a BaseException:
    GenQuiz's retry loop catches Exception, and retrying against a daily cap is pointless.
    The LLMService.generate_json wrapper turns it back into GenQuiz's normal (None, error).
    """

    def __init__(self, retry_after_s: Optional[float], reason: str):
        super().__init__(reason)
        self.retry_after_s = retry_after_s
        self.reason = reason


def parse_duration_s(text: Optional[str]) -> Optional[float]:
    """'14h9m36s' / '7m32.5s' / '450ms' / '2.5' -> seconds; None if unparseable."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    total, found = 0.0, False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", s, re.IGNORECASE):
        found = True
        v = float(num)
        u = unit.lower()
        total += v * 3600 if u == "h" else v * 60 if u == "m" else v / 1000 if u == "ms" else v
    return total if found else None


def _retry_after_from_body(body: str) -> Optional[float]:
    m = re.search(r"(?:try again|retry)\s+in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)", body or "", re.IGNORECASE)
    return parse_duration_s(m.group(1)) if m else None


def format_wait(seconds: Optional[float]) -> str:
    """Compact Groq-style duration, e.g. 14h9m, 7m32s, 45s (parseable by Academix)."""
    if not seconds or seconds <= 0:
        return "a few minutes"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m}m"
    if m:
        return f"{m}m{sec}s"
    return f"{sec}s"


def record_response(status: int, headers: Any, body: str = "") -> None:
    """Update the quota state from one Groq HTTP response (headers are case-insensitive)."""
    get = headers.get
    now = time.time()
    with _lock:
        _state["observed_at"] = now
        for key, hdr, conv in (
            ("requests_limit", "x-ratelimit-limit-requests", int),
            ("requests_remaining", "x-ratelimit-remaining-requests", int),
            ("tokens_limit", "x-ratelimit-limit-tokens", int),
            ("tokens_remaining", "x-ratelimit-remaining-tokens", int),
        ):
            v = get(hdr)
            if v is not None:
                try:
                    _state[key] = conv(v)
                except ValueError:
                    pass
        for key, hdr in (("requests_reset_s", "x-ratelimit-reset-requests"), ("tokens_reset_s", "x-ratelimit-reset-tokens")):
            v = parse_duration_s(get(hdr))
            if v is not None:
                _state[key] = v
        m = _OTPM_LIMIT_RE.search(body or "")
        if m:
            _state["otpm_limit"] = int(m.group(1))
        if status == 429 and _DAILY_RE.search(body or ""):
            wait = _retry_after_from_body(body) or parse_duration_s(get("retry-after")) or _state.get("requests_reset_s") or 3600.0
            _state["daily_block_until"] = now + wait
            kind = "tokens per day" if re.search(r"tokens per day|\bTPD\b", body, re.IGNORECASE) else "requests per day"
            _state["daily_block_reason"] = kind
        elif 200 <= status < 300:
            _state["daily_block_until"] = None
            _state["daily_block_reason"] = None


def daily_block_remaining_s() -> Optional[float]:
    with _lock:
        until = _state.get("daily_block_until")
    if until and until > time.time():
        return until - time.time()
    return None


def quota_snapshot() -> Dict[str, Any]:
    with _lock:
        snap = dict(_state)
    age = time.time() - snap["observed_at"] if snap["observed_at"] else None
    block = daily_block_remaining_s()
    return {
        "observed": snap["observed_at"] is not None,
        "age_s": round(age, 1) if age is not None else None,
        "requests_limit_per_day": snap["requests_limit"],
        "requests_remaining_today": snap["requests_remaining"],
        "requests_reset_s": round(snap["requests_reset_s"], 1) if snap["requests_reset_s"] is not None else None,
        "tokens_limit_per_minute": snap["tokens_limit"],
        "tokens_remaining_minute": snap["tokens_remaining"],
        "daily_limit_reached": block is not None,
        "daily_limit_kind": snap["daily_block_reason"] if block is not None else None,
        "daily_limit_resets_in_s": round(block, 0) if block is not None else None,
    }


def _estimate_tokens(kwargs: Dict[str, Any]) -> int:
    chars = sum(len(str(m.get("content", ""))) for m in kwargs.get("messages") or [] if isinstance(m, dict))
    return chars // 4 + int(kwargs.get("max_tokens") or 0)


def _pace(kwargs: Dict[str, Any], sleep=None) -> float:
    """Wait for the per-minute token window when it is known to be too small. Returns seconds waited."""
    with _lock:
        remaining = _state.get("tokens_remaining")
        reset = _state.get("tokens_reset_s")
        observed = _state.get("observed_at")
    if remaining is None or reset is None or observed is None:
        return 0.0
    left = reset - (time.time() - observed)
    if left <= 0 or left > _MAX_PACING_WAIT_S:
        return 0.0
    if remaining >= _estimate_tokens(kwargs):
        return 0.0
    (sleep or time.sleep)(left + 0.25)
    return left + 0.25


def _clamp_max_tokens(kwargs: Dict[str, Any]) -> None:
    """Never ask for more output than the per-minute output limit allows (Groq refuses it outright)."""
    with _lock:
        otpm = _state.get("otpm_limit")
    if otpm and int(kwargs.get("max_tokens") or 0) > otpm:
        kwargs["max_tokens"] = max(256, int(otpm * 0.95))


def _retry_per_minute(err: Any, sleep=None) -> bool:
    """
    For a per-minute limit, wait as long as Groq says (up to 65 s) and allow one retry.
    GenQuiz's own loop reacts to OTPM errors by retrying after 1.5 s without honouring
    "try again in 48.6s", so this inner wait is what makes the retry succeed.
    """
    try:
        body = err.response.text
    except Exception:
        body = str(err)
    if not _PER_MINUTE_RE.search(body or ""):
        return False
    if _TOO_LARGE_RE.search(body or ""):
        return _state.get("otpm_limit") is not None  # retry once with max_tokens clamped
    wait = _retry_after_from_body(body)
    if wait is None or wait > _MAX_MINUTE_WAIT_S:
        return False
    (sleep or time.sleep)(wait + 0.5)
    return True


def _daily_message(provider: str, retry_after_s: Optional[float], reason: str) -> str:
    return (
        f"API Rate limit reached ({provider}): the daily limit ({reason}) is used up. "
        f"Please try again in {format_wait(retry_after_s)}."
    )


_installed = False
_shared_http = None  # httpx.Client with the quota-recording response hook (replaceable in tests)


def on_response(response) -> None:
    """httpx response hook: record Groq rate-limit headers (and the 429 body)."""
    body = ""
    if response.status_code in (413, 429):
        try:
            response.read()
            body = response.text
        except Exception:
            body = ""
        # Log the provider's reason (GenQuiz reports only a generic message). IDs redacted.
        _log.warning("groq %s: %s", response.status_code, re.sub(r"\b(org|req|gsk)_[A-Za-z0-9]+", r"\1_<redacted>", body)[:400])
    record_response(response.status_code, response.headers, body)


def install() -> None:
    """Patch the Groq client and LLMService.generate_json in this process (idempotent)."""
    global _installed
    if _installed:
        return
    try:
        import groq
        import httpx
    except ImportError:  # Groq SDK not installed: nothing to guard
        _installed = True
        return

    global _shared_http
    if _shared_http is None:
        _shared_http = httpx.Client(
            timeout=httpx.Timeout(timeout=60.0, connect=5.0),
            event_hooks={"response": [on_response]},
        )
    base_cls = groq.Groq

    class GuardedGroq(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("max_retries", 0)       # L2
            kwargs.setdefault("http_client", _shared_http)
            super().__init__(*args, **kwargs)
            original_create = self.chat.completions.create

            def guarded_create(*a, **kw):
                for attempt in range(2):
                    block = daily_block_remaining_s()
                    if block is not None:                 # L3: no request while blocked
                        raise QuotaExhausted(block, _state.get("daily_block_reason") or "requests per day")
                    _clamp_max_tokens(kw)
                    _pace(kw)                             # L5
                    try:
                        return original_create(*a, **kw)
                    except groq.APIStatusError as err:
                        if getattr(err, "status_code", None) not in (413, 429):
                            raise
                        block = daily_block_remaining_s()
                        if block is not None:
                            raise QuotaExhausted(block, _state.get("daily_block_reason") or "requests per day")
                        if attempt == 0 and _retry_per_minute(err):
                            continue
                        raise

            self.chat.completions.create = guarded_create

    groq.Groq = GuardedGroq

    import llm_service

    original_generate_json = llm_service.LLMService.generate_json

    def generate_json(self, *args, **kwargs):
        try:
            return original_generate_json(self, *args, **kwargs)
        except QuotaExhausted as q:
            return None, _daily_message(getattr(self, "provider", "groq"), q.retry_after_s, q.reason)

    generate_json.__wrapped__ = original_generate_json  # type: ignore[attr-defined]
    llm_service.LLMService.generate_json = generate_json
    _installed = True


def _reset_for_tests() -> None:
    with _lock:
        for k in _state:
            _state[k] = None
