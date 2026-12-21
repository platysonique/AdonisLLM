"""The go-between of the phone fingerprint test. A test, not a feature.

His words, 2026-12-21: «lets to a quick test on the qr and bluetooth, create it and give me the link to put
in my browser so i can scan it». And when I said a phone needs the internet for it: «UM, YEAH IT DOES. you
fucking download a qrcode maker.»

So the QR code is our own. The page on the computer asks for a test code and shows it as a QR code; the phone
scans it, opens THIS machine directly over the network, and says what happened under that code; the page on
the computer reads it back. No relay, no Bluetooth, no internet.

Only plain lines pass through here (a tick, a cross or a note, and a sentence). No key and no secret is sent,
nothing is written to disk, and a test code ends after ten minutes.
"""
from __future__ import annotations

import io
import secrets
import threading
import time
from urllib.parse import urlsplit

_LIFE = 600.0          # seconds a test code lives
_MOST_CODES = 24       # test codes kept at once
_MOST_REPORTS = 16     # reports under one code
_MOST_LINES = 24       # lines in one report
_LINE = 300            # characters in one line
_KINDS = ("yes", "no", "note")
_THIS_MACHINE = ("localhost", "127.0.0.1", "::1")
_PHONE_PAGE = "/ui/passkey-test/phone"

_lock = threading.Lock()
_codes: dict[str, dict] = {}


def _sweep(now: float) -> None:
    for code in [c for c, v in _codes.items() if now - v["made"] > _LIFE]:
        del _codes[code]
    while len(_codes) >= _MOST_CODES:
        del _codes[min(_codes, key=lambda c: _codes[c]["made"])]


def _qr(text: str) -> str:
    """The QR code of `text`, as a picture the page can show as it is (black on white, with its quiet edge)."""
    import segno                      # the QR code maker; the only thing here that is not ours
    out = io.BytesIO()
    segno.make(text, error="m").save(out, kind="svg", scale=6, border=3, dark="#000", light="#fff",
                                     xmldecl=False, svgns=True, nl=False)
    return out.getvalue().decode("utf-8")


def _opened_at(origin: str) -> str | None:
    """The address the computer's page was opened at, if a phone could use it too."""
    origin = (origin or "").strip()
    if not origin or len(origin) > 200:
        return None
    try:
        parts = urlsplit(origin)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.hostname in _THIS_MACHINE:
        return None
    return f"{parts.scheme}://{parts.netloc}"


def start(origin: str, addresses: list[dict], port: int, problems: list[str]) -> dict:
    """A new test code, and every way a phone could reach this machine with it, each with its QR code."""
    now = time.time()
    code = secrets.token_urlsafe(12)
    with _lock:
        _sweep(now)
        _codes[code] = {"made": now, "reports": []}
    ways, seen = [], set()

    def add(label: str, base: str) -> None:
        if base in seen:
            return
        seen.add(base)
        link = f"{base}{_PHONE_PAGE}?t={code}"
        ways.append({"label": label, "link": link, "svg": _qr(link)})

    # Found with his phone, 2026-12-21 («it didn't ask me for a thumb...»): at a plain number address the phone
    # reaches this machine but its browser will not offer the fingerprint. Only an https name does. So the
    # code that CAN ask for the thumb is shown first, and each code says which kind it is.
    opened = _opened_at(origin)
    if opened and opened.startswith("https://"):
        add("The https name this page was opened at · the phone can ask for your fingerprint here", opened)
    for a in addresses:
        if a.get("kind") in ("wired network", "Wi-Fi"):
            add(f"Your own network ({a['kind']}), plain address · reaches this machine, but no fingerprint",
                f"http://{a['address']}:{port}")
    if opened:
        add("The address this page was opened at · plain, so no fingerprint", opened)
    return {"ticket": code, "ways": ways, "seconds": int(_LIFE), "problems": problems}


def report(code: str, title: str, lines) -> bool:
    """The phone says what happened. False when the test code is not known or has run out."""
    kept = []
    for one in (lines if isinstance(lines, list) else [])[:_MOST_LINES]:
        if isinstance(one, dict) and one.get("kind") in _KINDS and isinstance(one.get("text"), str):
            kept.append({"kind": one["kind"], "text": one["text"][:_LINE]})
    now = time.time()
    with _lock:
        _sweep(now)
        held = _codes.get(code)
        if held is None:
            return False
        if len(held["reports"]) < _MOST_REPORTS:
            held["reports"].append({"at": now, "title": str(title or "")[:_LINE], "lines": kept})
    return True


def status(code: str) -> dict:
    """What the phone has said so far under this test code."""
    now = time.time()
    with _lock:
        _sweep(now)
        held = _codes.get(code)
        if held is None:
            return {"known": False, "reports": []}
        return {"known": True, "reports": list(held["reports"]),
                "seconds_left": max(0, int(_LIFE - (now - held["made"])))}
