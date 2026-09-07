"""In-app log tail.

Diagnostics belong IN the app: the operator develops against this UI, and
"go read journalctl in another terminal" is a side channel he should not need.
A bounded ring buffer costs nothing and survives no matter how the server was
started -- journald, foreground, or a terminal that has since closed.

Records are captured through the logging tree (uvicorn's access + error
loggers included), so the request line that appears in the journal appears
here too, in the same order.
"""
from __future__ import annotations

import collections
import logging
import threading
import time

_MAX = 2000
_LOCK = threading.Lock()
_RING: collections.deque = collections.deque(maxlen=_MAX)
_SEQ = 0


class RingHandler(logging.Handler):
    """Store formatted records in memory. Never raises into the caller."""

    def emit(self, record: logging.LogRecord) -> None:
        global _SEQ
        try:
            msg = record.getMessage()
        except Exception:
            return
        try:
            with _LOCK:
                _SEQ += 1
                _RING.append({
                    "seq": _SEQ,
                    "t": record.created,
                    "level": record.levelname,
                    "name": record.name,
                    "msg": msg[:20000],
                })
        except Exception:
            return


def install() -> None:
    """Attach to the loggers that actually carry server traffic."""
    h = RingHandler()
    h.setLevel(logging.INFO)
    # ROOT plus only the loggers uvicorn marks propagate=False. Attaching to
    # "adonisllm" as well stored every record TWICE -- once here and once via
    # propagation to root -- and the model trace showed every thought doubled.
    for name in ("", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        if not any(isinstance(x, RingHandler) for x in lg.handlers):
            lg.addHandler(h)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)


MODEL_LOGGER = "adonisllm.model"     # the inference trace lives on this name


def tail(limit: int = 300, after: int = 0, level: str = "",
         name: str = "") -> dict:
    """Newest `limit` lines, or everything after `after` when polling live.

    `name` filters by logger — "adonisllm.model" is the inference trace
    (what went in, what it thought, what it said).
    """
    with _LOCK:
        rows = list(_RING)
    if after:
        rows = [r for r in rows if r["seq"] > after]
    if name:
        rows = [r for r in rows if r["name"] == name]
    if level:
        want = level.upper()
        rows = [r for r in rows if r["level"] == want]
    rows = rows[-max(1, min(limit, _MAX)):]
    return {"lines": rows,
            "last_seq": rows[-1]["seq"] if rows else after,
            "dropped": _SEQ > _MAX and not after}


def as_text(rows: list[dict]) -> str:
    out = []
    for r in rows:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["t"]))
        out.append(f"{ts}  {r['level']:<8} {r['name']:<16} {r['msg']}")
    return "\n".join(out)
