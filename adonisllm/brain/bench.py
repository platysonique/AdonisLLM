"""THE STANDARD BENCH — one prompt that measures speed AND whether the answer is right.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

Operator, 2026-09-19: "create a test prompt that matters both in input and
output." Both halves are deliberate:

  INPUT that matters  — ~1,500 tokens of real code. Short prompts do not measure
                        prefill: fixed per-request overhead dominates and the
                        number is noise (measured: a 27-token prompt reported
                        46.9 tok/s on a lane that really runs 467).
  OUTPUT that matters — the task cannot be answered in a sentence. It needs the
                        model to hold the whole file, find one real defect among
                        three plausible decoys, and finish in a fixed shape.

And the half every "benchmark" skips: THE ANSWER IS GRADED. A model that writes
30 tok/s and blames the wrong function is worse than one at 10 tok/s that is
right. Speed alone is a vanity number -- his words: "What does speed mean when
the fucking accuracy is lower?"

The defect under test is a real shape from this very repo: a value where
"absent" and "zero" collapse into the same thing, so the caller cannot tell them
apart and picks the dangerous branch. Same family as the last_load bug and the
nine-samplers bug. The decoys are things that LOOK wrong and are not.

LAW: no regex. Grading is substring + token containment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# The input. Real code, with one real defect and three decoys.
# --------------------------------------------------------------------------
_SOURCE = '''
"""Retry policy for the upload worker."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

log = logging.getLogger("uploader")

DEFAULT_TIMEOUT = 30
DEFAULT_RETRIES = 3
_CONFIG = Path("/etc/uploader/policy.json")


def _read_config() -> dict:
    """Read the policy file. A missing or broken file is not fatal: the
    worker falls back to the defaults below and says so in the log."""
    if not _CONFIG.exists():
        log.info("no policy file at %s - using defaults", _CONFIG)
        return {}
    try:
        return json.loads(_CONFIG.read_text())
    except (OSError, ValueError) as exc:
        # Deliberate: a corrupt policy file must not take the worker down.
        # We log loudly and run on defaults.
        log.error("policy file unreadable (%s) - using defaults", exc)
        return {}


def _coerce_timeout(raw: dict) -> int:
    """Seconds to wait on a single upload attempt."""
    return int(raw.get("timeout_seconds") or 0)


def _coerce_retries(raw: dict) -> int:
    """How many attempts before giving up."""
    value = raw.get("max_retries")
    if value is None:
        return DEFAULT_RETRIES
    return max(0, int(value))


def _backoff_for(attempt: int) -> float:
    """Exponential backoff, capped so a long outage does not park a worker
    for an hour. attempt is 1-based."""
    return min(60.0, 0.5 * (2 ** (attempt - 1)))


class UploadPolicy:
    def __init__(self) -> None:
        raw = _read_config()
        self.timeout = _coerce_timeout(raw)
        self.retries = _coerce_retries(raw)
        log.info("policy: timeout=%s retries=%s", self.timeout, self.retries)

    def run(self, send, payload) -> bool:
        """Try to send payload. Returns True on success.

        send(payload, timeout=...) must raise on failure. A timeout of 0 means
        'wait as long as it takes' - the transport treats it as no deadline.
        """
        last = None
        for attempt in range(1, self.retries + 2):
            try:
                send(payload, timeout=self.timeout)
                return True
            except Exception as exc:
                last = exc
                if attempt > self.retries:
                    break
                delay = _backoff_for(attempt)
                log.warning("attempt %d failed (%s) - retrying in %.1fs",
                            attempt, exc, delay)
                time.sleep(delay)
        log.error("giving up after %d attempts: %s", self.retries + 1, last)
        return False
'''.strip()


_TRANSPORT = '''
"""Blocking HTTP transport used by the upload worker."""
from __future__ import annotations

import socket
import ssl
import logging

log = logging.getLogger("uploader.transport")

_MAX_CHUNK = 1 << 16


class TransportError(RuntimeError):
    pass


def _connect(host: str, port: int, timeout: float | None) -> socket.socket:
    """Open a socket.

    timeout=None means BLOCK FOREVER - this is socket's own convention and we
    keep it, because some deployments genuinely want an upload to sit and wait
    rather than fail during a long maintenance window.
    """
    sock = socket.create_connection((host, port), timeout=timeout)
    return sock


def _deadline_from(timeout) -> float | None:
    """Translate the policy's timeout into a socket deadline.

    A positive number is seconds. ZERO MEANS NO DEADLINE and is passed through
    as None, matching _connect's documented behaviour above.
    """
    if not timeout:
        return None
    return float(timeout)


def send(payload: bytes, timeout=None, host: str = "intake.internal",
         port: int = 8443) -> None:
    """Send payload, raising TransportError on any failure.

    Note the asymmetry that callers get wrong: `timeout` here is the WHOLE
    operation budget, not a per-chunk one. A slow-but-alive peer therefore
    cannot be distinguished from a dead one except by this deadline.
    """
    deadline = _deadline_from(timeout)
    sock = None
    try:
        sock = _connect(host, port, deadline)
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(sock, server_hostname=host) as tls:
            view = memoryview(payload)
            while view:
                sent = tls.send(view[:_MAX_CHUNK])
                if sent == 0:
                    raise TransportError("peer accepted nothing")
                view = view[sent:]
            ack = tls.recv(16)
            if ack != b"OK":
                raise TransportError(f"bad ack: {ack!r}")
    except (OSError, ssl.SSLError) as exc:
        raise TransportError(str(exc)) from exc
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
'''.strip()

SYSTEM = (
    "You are a careful code reviewer. You read the whole file before answering. "
    "You report only defects you can point to in the code, and you say plainly "
    "when something that looks suspicious is in fact correct."
)

TASK = """Below is a module from a working service. It contains exactly ONE defect that
can cause the worker to hang forever. Several other things in the file look
questionable but are correct and deliberate.

Review it and answer with these four sections, in this order:

1. THE DEFECT - name the function and explain in your own words how it produces
   a hang. Be specific about what two different situations become
   indistinguishable, and which one the caller then assumes.
2. HOW IT REACHES THE HANG - trace it from the config file to the call that
   never returns.
3. NOT THE DEFECT - list the things that look wrong but are fine, and say why
   each one is fine.
4. THE FIX - the smallest change that fixes it without changing behaviour that
   is currently correct.

End your reply with the verdict line, then a terminator on its own line:

VERDICT: <function_name>
###END

policy.py:
```python
%s
```

transport.py:
```python
%s
```""" % (_SOURCE, _TRANSPORT)

PROMPT = TASK

# The stop sentinel. llama.cpp ends generation when a stop string is produced
# and does NOT include it, so the VERDICT line survives and the model cannot
# wander past it. Stopping on "VERDICT:" itself would cut the answer we want.
STOP = ["###END"]

# Budget. MEASURED 2026-09-21: at 900 tokens FIVE of six answers were truncated
# mid-word -- "def _coerce_timeout(raw", "So the" -- and scored as if the model
# had failed to follow the format. It had not; the bench was starving it. A
# complete answer runs ~700-950 tokens, so the budget is set well clear of that
# and the sentinel ends the turn early when the model is done.
MAX_TOKENS = 2000


# --------------------------------------------------------------------------
# Grading. No regex -- containment only.
# --------------------------------------------------------------------------
_ANSWER = "_coerce_timeout"
_DECOYS = ("_read_config", "_backoff_for", "_coerce_retries")

# The reasoning we require: absent and zero collapse, and 0 means "no deadline".
_CAUSE_ABSENT = ("missing", "absent", "not set", "not present", "no key",
                 "unset", "omitted", "does not exist", "isn't set", "is not set")
_CAUSE_ZERO = ("0", "zero")
_CAUSE_FOREVER = ("no deadline", "forever", "never returns", "no timeout",
                  "wait as long", "indefinitely", "hang", "block forever")


@dataclass
class Grade:
    verdict_ok: bool = False          # final line names the right function
    consistent: bool = False          # THE DEFECT section names that same function
    named_defect: bool = False        # names it anywhere
    explained_collapse: bool = False  # absent vs zero become the same
    explained_hang: bool = False      # 0 = no deadline -> waits forever
    cleared_decoys: list[str] = field(default_factory=list)
    blamed_decoys: list[str] = field(default_factory=list)
    shape_ok: bool = False            # all four sections present
    score: int = 0                    # 0..100
    notes: list[str] = field(default_factory=list)


def _section(text: str, start: str, end: str | None) -> str:
    """The slice between two headings. str.find only -- no regex (house law).

    Needed because an answer can name the right function in its VERDICT line
    while its own explanation blames a different one. MEASURED 2026-09-19: a
    reply scored 100/100 whose section 1 read "Function: transport.send" and
    whose last line read "VERDICT: _coerce_timeout". Both cannot be the defect.
    A grader that cannot see that contradiction is not grading."""
    low = text.lower()
    a = low.find(start.lower())
    if a < 0:
        return ""
    b = low.find(end.lower(), a + len(start)) if end else -1
    return text[a:b] if b > a else text[a:]


def _last_line(text: str) -> str:
    for line in reversed((text or "").strip().splitlines()):
        t = line.strip()
        if t and t != "###END":
            return t
    return ""


def truncated(text: str, generated: int, budget: int) -> bool:
    """Did the bench cut the answer off? A score is meaningless if it did."""
    return generated >= budget and "VERDICT:" not in (text or "")


def grade(answer: str) -> Grade:
    """Score one reply. Deliberately strict about the verdict line: a model that
    cannot follow a fixed output shape cannot be driven by a program."""
    g = Grade()
    text = answer or ""
    low = text.lower()

    last = _last_line(text)
    if last.upper().startswith("VERDICT:"):
        g.verdict_ok = _ANSWER in last
        if not g.verdict_ok:
            g.notes.append(f"verdict line named the wrong function: {last!r}")
    else:
        g.notes.append("no VERDICT line at the end (asked for, not produced)")

    g.named_defect = _ANSWER in text

    # THE DEFECT section must name the same function the verdict does.
    sect1 = _section(text, "THE DEFECT", "HOW IT REACHES")
    # Not "is the right name somewhere in here" -- that passes when the right
    # function is a supporting mention inside a wrong explanation. MEASURED
    # 2026-09-19: a reply opened "Function: transport.send", described the wrong
    # pair of indistinguishable cases, mentioned _coerce_timeout in passing, and
    # scored 100. The FIRST function it names is the one it is blaming.
    _CANDIDATES = (_ANSWER,) + _DECOYS + ("transport.send", "_deadline_from",
                                          "_connect", "UploadPolicy.run")
    first, at = "", len(sect1) + 1
    for cand in _CANDIDATES:
        i = sect1.find(cand)
        if 0 <= i < at:
            first, at = cand, i
    g.consistent = first == _ANSWER
    if sect1 and not g.consistent:
        g.notes.append("the explanation blames a different function than the verdict"
                       + (f" (section 1 names {first} first)" if first else ""))
    elif not sect1:
        g.notes.append("no THE DEFECT section to check against the verdict")

    # the collapse: it must say absent and zero end up the same
    if any(w in low for w in _CAUSE_ABSENT) and any(w in low for w in _CAUSE_ZERO):
        g.explained_collapse = True
    else:
        g.notes.append("did not say that a missing value and 0 become indistinguishable")

    if any(w in low for w in _CAUSE_FOREVER):
        g.explained_hang = True
    else:
        g.notes.append("did not connect timeout=0 to waiting with no deadline")

    # decoys: naming one is fine ONLY in the 'not the defect' sense. We can at
    # least catch the fatal case -- a decoy in the verdict line.
    for d in _DECOYS:
        if d in text:
            g.cleared_decoys.append(d)
        if d in last:
            g.blamed_decoys.append(d)
            g.notes.append(f"blamed a decoy in the verdict: {d}")

    sections = ("THE DEFECT", "HOW IT REACHES", "NOT THE DEFECT", "THE FIX")
    present = sum(1 for s in sections if s.lower() in low)
    g.shape_ok = present == len(sections)
    if not g.shape_ok:
        g.notes.append(f"{present} of 4 requested sections present")

    g.score = (
        (35 if g.verdict_ok else 0)
        + (25 if g.consistent else 0)
        + (5 if g.named_defect else 0)
        + (15 if g.explained_collapse else 0)
        + (15 if g.explained_hang else 0)
        + (15 if g.shape_ok else 0)
        - (40 if g.blamed_decoys else 0)
    )
    g.score = max(0, min(100, g.score))
    return g


def summary(g: Grade) -> str:
    bits = [f"{g.score}/100"]
    bits.append("verdict ✓" if g.verdict_ok else "verdict ✗")
    bits.append("consistent ✓" if g.consistent else "consistent ✗")
    bits.append("cause ✓" if (g.explained_collapse and g.explained_hang) else "cause ✗")
    bits.append("shape ✓" if g.shape_ok else "shape ✗")
    return " · ".join(bits)
