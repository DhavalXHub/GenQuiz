"""
perf_metrics.py - Lightweight per-stage performance instrumentation for GenQuiz.

Design:
- Standard library only (time.perf_counter, contextvars, threading).
- A recorder is active only inside `record_generation()`; every helper is a
  no-op otherwise, so instrumentation never changes un-instrumented behaviour.
- Records numbers and stage names only: never prompts, document text, or keys.
- Stages inside a `scope("retry")` block are prefixed ("retry.decode") so retry
  cost is reported separately without double counting main-pass stages.
"""

import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional

_ACTIVE: ContextVar[Optional["PerfRecorder"]] = ContextVar("genquiz_perf_recorder", default=None)
_LAST = threading.local()

# Process-wide model state markers (cold vs warm detection)
_MODEL_STATE: Dict[str, bool] = {"loaded_in_process": False, "first_inference_done": False}

# Display order for the stage table
STAGE_ORDER = [
    "pdf_extraction",
    "model_load",
    "passage_retrieval",
    "few_shot_selection",
    "prompt_construction",
    "tokenization",
    "prefill",
    "decode",
    "parsing",
    "validation",
    "api_request",
    "response_parsing",
    "post_validation",
    "result_assembly",
]


class PerfRecorder:
    """Accumulates stage durations, counters and metadata for one generation run."""

    def __init__(self) -> None:
        self.stages: Dict[str, Dict[str, float]] = {}
        self.counters: Dict[str, int] = {}
        self.meta: Dict[str, Any] = {}
        self.wall: Dict[str, float] = {}
        self._scopes: List[str] = []
        self._start = time.perf_counter()
        self.total_s: Optional[float] = None

    def _name(self, name: str) -> str:
        return ".".join(self._scopes + [name]) if self._scopes else name

    def add_time(self, name: str, seconds: float) -> None:
        key = self._name(name)
        entry = self.stages.setdefault(key, {"seconds": 0.0, "calls": 0})
        entry["seconds"] += max(0.0, float(seconds))
        entry["calls"] += 1

    def incr(self, name: str, amount: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + int(amount)

    def set_meta(self, **values: Any) -> None:
        self.meta.update(values)

    def to_dict(self) -> Dict[str, Any]:
        total = self.total_s if self.total_s is not None else time.perf_counter() - self._start
        measured = sum(v["seconds"] for v in self.stages.values())
        ordered = sorted(
            self.stages.items(),
            key=lambda kv: (
                STAGE_ORDER.index(kv[0].split(".")[-1]) if kv[0].split(".")[-1] in STAGE_ORDER else len(STAGE_ORDER),
                kv[0].count("."),
                kv[0],
            ),
        )
        return {
            "total_s": round(total, 4),
            "measured_s": round(measured, 4),
            "unaccounted_s": round(max(0.0, total - measured), 4),
            "stages": [
                {
                    "stage": k,
                    "seconds": round(v["seconds"], 4),
                    "calls": int(v["calls"]),
                    "pct_of_total": round(100.0 * v["seconds"] / total, 1) if total > 0 else 0.0,
                }
                for k, v in ordered
            ],
            "counters": dict(self.counters),
            "wall": dict(self.wall),
            "meta": dict(self.meta),
        }


def current() -> Optional[PerfRecorder]:
    """Return the active recorder, or None when not recording."""
    return _ACTIVE.get()


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time a block under `name` when a recorder is active; otherwise a no-op."""
    rec = _ACTIVE.get()
    if rec is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        rec.add_time(name, time.perf_counter() - t0)


@contextmanager
def scope(prefix: str) -> Iterator[None]:
    """Prefix stage names recorded inside the block (e.g. 'retry')."""
    rec = _ACTIVE.get()
    if rec is None:
        yield
        return
    rec._scopes.append(prefix)
    try:
        yield
    finally:
        rec._scopes.pop()


def push_scope(prefix: str) -> None:
    """Non-context-manager form of `scope()` for code paths with loop control flow."""
    rec = _ACTIVE.get()
    if rec is not None:
        rec._scopes.append(prefix)


def pop_scope() -> None:
    rec = _ACTIVE.get()
    if rec is not None and rec._scopes:
        rec._scopes.pop()


def add_time(name: str, seconds: float) -> None:
    rec = _ACTIVE.get()
    if rec is not None:
        rec.add_time(name, seconds)


def add_wall(name: str, seconds: float) -> None:
    """Accumulate an overlapping wall-clock span (not summed into stage totals)."""
    rec = _ACTIVE.get()
    if rec is not None:
        rec.wall[name] = round(rec.wall.get(name, 0.0) + max(0.0, float(seconds)), 4)


def incr(name: str, amount: int = 1) -> None:
    rec = _ACTIVE.get()
    if rec is not None:
        rec.incr(name, amount)


def set_meta(**values: Any) -> None:
    rec = _ACTIVE.get()
    if rec is not None:
        rec.set_meta(**values)


def _cuda_ready() -> bool:
    """True only if torch is already imported and CUDA is available (never imports torch)."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_available())
    except Exception:
        return False


def cuda_sync() -> None:
    """Synchronize CUDA for accurate GPU timing, only while recording."""
    if _ACTIVE.get() is not None and _cuda_ready():
        try:
            sys.modules["torch"].cuda.synchronize()
        except Exception:
            pass


@contextmanager
def record_generation(**meta: Any) -> Iterator[PerfRecorder]:
    """
    Activate a recorder for one generation run. The finished report is stored
    thread-locally and is available via `last_report()` even if the run raises.
    """
    rec = PerfRecorder()
    rec.set_meta(**meta)
    gpu = _cuda_ready()
    if gpu:
        try:
            sys.modules["torch"].cuda.reset_peak_memory_stats()
        except Exception:
            gpu = False
    token = _ACTIVE.set(rec)
    try:
        yield rec
        rec.set_meta(status="success")
    except Exception as exc:
        rec.set_meta(status="error", error_type=type(exc).__name__)
        raise
    finally:
        rec.total_s = time.perf_counter() - rec._start
        if gpu or _cuda_ready():
            try:
                torch = sys.modules["torch"]
                rec.set_meta(
                    gpu_name=torch.cuda.get_device_name(0),
                    peak_gpu_allocated_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    peak_gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                )
            except Exception:
                pass
        _ACTIVE.reset(token)
        _LAST.report = rec.to_dict()


def last_report() -> Optional[Dict[str, Any]]:
    """Return the report of the most recent run in this thread, if any."""
    return getattr(_LAST, "report", None)


def mark_model_loaded() -> None:
    _MODEL_STATE["loaded_in_process"] = True


def model_state() -> Dict[str, bool]:
    return dict(_MODEL_STATE)


class GenerationTimer:
    """
    Pure observer passed to `model.generate(logits_processor=...)`.
    Its first call happens right after the prefill forward pass, which splits
    generate() time into prefill vs decode. Scores are returned unchanged.
    """

    def __init__(self, t_start: float) -> None:
        self.t_start = t_start
        self.t_first: Optional[float] = None
        self.steps = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.t_first is None:
            cuda_sync()
            self.t_first = time.perf_counter()
        self.steps += 1
        return scores


def generation_timer() -> Optional[GenerationTimer]:
    """Return a timer for one generate() call when recording, else None."""
    if _ACTIVE.get() is None:
        return None
    cuda_sync()
    return GenerationTimer(time.perf_counter())


def finish_generation_timer(timer: Optional[GenerationTimer], batch_size: int) -> None:
    """Record prefill/decode split and token-step counts for one generate() call."""
    rec = _ACTIVE.get()
    if rec is None or timer is None:
        return
    cuda_sync()
    t_end = time.perf_counter()
    first = timer.t_first if timer.t_first is not None else t_end
    rec.add_time("prefill", first - timer.t_start)
    rec.add_time("decode", t_end - first)
    rec.incr(rec._name("generate_calls"))
    rec.incr(rec._name("decode_steps"), timer.steps)
    rec.incr(rec._name("sequences"), batch_size)
    if not _MODEL_STATE["first_inference_done"]:
        _MODEL_STATE["first_inference_done"] = True
        rec.set_meta(includes_first_inference_in_process=True)
