"""REGISTERED DEVICES and the fingerprint unlock (his orders 2026-12-21).

His words: «is there any way to add bluetooth biometric unlocking?» · «we would also have to register a
device right? Well, i'd like to register multiple ones so no limit but a MASTER must be set.» · «The first
person to register is the master anyways.» · «master can delete anything even if its password protected.» ·
«BUILD AWAY».

HOW IT HOLDS TOGETHER

  one OWNER key pair      Made in the browser when the first device registers. Its PUBLIC half is kept here
                          in the clear. Its PRIVATE half never reaches this server unsealed.
  one copy per device     The private half, sealed under a secret only that device can produce, and only
                          after its fingerprint (the passkey's secret, proven with his phone on 2026-12-21:
                          256 bits, the same every time). Kept here; useless without that device.
  one recovery copy       The private half sealed under a recovery code shown once. The only way back in
                          when the master device is gone.
  a keyhole per thing     When a locked bank, thread or note is opened with its password, its key is sealed
                          a second time TO the owner's public key (brain/pubkey.py). So every locked thing
                          has two keyholes: its password, and the fingerprint of any registered device.

Fingerprint unlock: the device proves itself here (a signed fresh challenge, checked by this server), gets
its sealed copy back, opens the owner key IN THE BROWSER, opens the thing's keyhole there, and hands this
server only that one thing's key: exactly what the server would hold after a password unlock.

THE MASTER is the first device registered, until it hands the role on. Only the master adds a device,
removes one, hands the role on, or deletes a locked thing without its password. Each of those needs the
master's fingerprint AT THAT MOMENT: a proof this server checked, turned into a pass that works once.

A passkey belongs to the NAME it was made at (localhost, a Tailscale name, a person's own domain). This
file knows nothing about any of them: a device's record carries the name it was registered at, and a proof
is only accepted from that name.

MECCA (A not resolved to B, C acts): a keyhole that cannot be added is SAID in the log and in state(),
never silent, and the password keeps working; a challenge, ticket or pass that is not used simply ends.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from ..config import ROOT
from . import pubkey, sqlbox, vault

_log = logging.getLogger("adonisllm")

_CHALLENGE_LIFE = 180.0      # seconds a challenge waits for a fingerprint
_TICKET_LIFE = 120.0         # seconds a proven device may hand over keys
_PASS_LIFE = 120.0           # seconds a master pass waits to be used, once
_READY: set[str] = set()
_LOCK = threading.Lock()
_CHALLENGES: dict[str, float] = {}
_TICKETS: dict[str, tuple] = {}
_PASSES: dict[str, tuple] = {}
_TROUBLE: dict[str, str] = {}      # scope -> why its keyhole could not be added

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS devices (id TEXT PRIMARY KEY, cred TEXT NOT NULL, site TEXT NOT NULL,"
    " name TEXT NOT NULL, added REAL NOT NULL, pub BLOB NOT NULL, wrap BLOB NOT NULL,"
    " transports TEXT NOT NULL DEFAULT '[]', gone REAL)",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
    "CREATE TABLE IF NOT EXISTS keyholes (scope TEXT PRIMARY KEY, once BLOB NOT NULL, blob BLOB NOT NULL,"
    " made REAL NOT NULL)",
)


class Refused(Exception):
    """A proof, a pass or a request that this server does not accept, with the reason in words."""


def _home() -> Path:
    return ROOT / "keys"


def _db() -> Path:
    p = _home() / "devices.sqlite3"
    if str(p) not in _READY:
        sqlbox.write(p, lambda c: [c.execute(s) for s in _SCHEMA])
        _READY.add(str(p))
    return p


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _un(text, what: str, most: int = 8192) -> bytes:
    """Bytes from base64 (plain or the web-safe kind a passkey id comes in)."""
    if not isinstance(text, str) or not text or len(text) > most * 2:
        raise Refused(f"{what} is missing")
    t = text.strip().replace("-", "+").replace("_", "/")
    try:
        return base64.b64decode(t + "=" * (-len(t) % 4), validate=True)
    except ValueError:
        raise Refused(f"{what} is not readable") from None


def _meta(key: str) -> str | None:
    rows = sqlbox.read(_db(), "SELECT value FROM meta WHERE key=?", (key,))
    return rows[0]["value"] if rows else None


def _set_meta(c, key: str, value: str) -> None:
    c.execute("INSERT INTO meta (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
              (key, value))


def _live() -> list:
    return sqlbox.read(_db(), "SELECT * FROM devices WHERE gone IS NULL ORDER BY added")


def _sweep(now: float) -> None:
    for table in (_CHALLENGES,):
        for k in [k for k, t in table.items() if t < now]:
            del table[k]
    for table in (_TICKETS, _PASSES):
        for k in [k for k, v in table.items() if v[1] < now]:
            del table[k]


# ---- what there is -----------------------------------------------------------
def state() -> dict:
    """Who is registered, who the master is, and how many locked things have a fingerprint keyhole."""
    master = _meta("master")
    devs = [{"id": r["id"], "name": r["name"], "site": r["site"], "added": r["added"],
             "master": r["id"] == master, "kinds": json.loads(r["transports"] or "[]")} for r in _live()]
    holes = [r["scope"] for r in sqlbox.read(_db(), "SELECT scope FROM keyholes ORDER BY scope")]
    return {"set_up": _meta("owner_pub") is not None, "devices": devs, "master": master if devs else None,
            "keyholes": holes, "not_added": dict(_TROUBLE)}


def credentials(site: str) -> list[dict]:
    """The passkeys registered at this name: what the browser is told to ask for."""
    return [{"id": r["cred"], "kinds": json.loads(r["transports"] or "[]")}
            for r in _live() if r["site"] == (site or "").strip().lower()]


def challenge() -> str:
    """A fresh random challenge for one fingerprint. It is accepted once, within three minutes."""
    c = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii").rstrip("=")
    now = time.time()
    with _LOCK:
        _sweep(now)
        while len(_CHALLENGES) >= 400:                    # nobody can fill the memory by asking
            del _CHALLENGES[min(_CHALLENGES, key=_CHALLENGES.get)]
        _CHALLENGES[c] = now + _CHALLENGE_LIFE
    return c


def _client(client_b64, wanted: str) -> tuple[bytes, str]:
    """Check what the browser says it signed: the kind, OUR challenge (used up here), and the name it was
    opened at. Returns (the bytes, that name)."""
    raw = _un(client_b64, "the browser's record of the fingerprint")
    try:
        d = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise Refused("the browser's record of the fingerprint is not readable") from None
    if not isinstance(d, dict) or d.get("type") != wanted:
        raise Refused("that is not the kind of fingerprint proof asked for")
    if d.get("crossOrigin") is True:
        raise Refused("the fingerprint was asked for by a page inside another site")
    now = time.time()
    with _LOCK:
        _sweep(now)
        fresh = _CHALLENGES.pop(str(d.get("challenge") or ""), None)
    if fresh is None:
        raise Refused("that fingerprint answers no question this server asked, or it took too long: try again")
    try:
        site = (urlsplit(str(d.get("origin") or "")).hostname or "").lower()
    except ValueError:
        site = ""
    if not site:
        raise Refused("the browser did not say which address it was opened at")
    return raw, site


# ---- registering ----------------------------------------------------------------
def _new_device(c, d: dict, site: str) -> str:
    cred = base64.urlsafe_b64encode(_un(d.get("cred"), "the passkey's id")).decode("ascii").rstrip("=")
    pub = _un(d.get("pub"), "the passkey's public key")
    wrap = _un(d.get("wrap"), "the device's sealed copy of the owner key")
    if not pubkey.is_key(pub):
        raise Refused("the passkey's public key is not one this server can check")
    name = " ".join(str(d.get("name") or "").split())[:60] or "A device"
    kinds = [str(k)[:20] for k in (d.get("kinds") or []) if isinstance(k, str)][:8]
    if c.execute("SELECT 1 FROM devices WHERE cred=? AND gone IS NULL", (cred,)).fetchone():
        raise Refused("this passkey is already registered")
    did = "d-" + secrets.token_hex(6)
    c.execute("INSERT INTO devices (id, cred, site, name, added, pub, wrap, transports) VALUES (?,?,?,?,?,?,?,?)",
              (did, cred, site, name, time.time(), pub, wrap, json.dumps(kinds)))
    return did


def _recovery(d: dict) -> tuple[str, str]:
    """(the recovery copy, the mark of the recovery proof) from a request. The proof itself is not kept."""
    wrap = _un(d.get("recovery_wrap"), "the recovery copy of the owner key")
    auth = _un(d.get("recovery_auth"), "the recovery proof")
    if len(auth) < 32:
        raise Refused("the recovery proof is too short")
    return _b64(wrap), hashlib.sha256(auth).hexdigest()


def setup(d: dict) -> dict:
    """The FIRST device: it becomes the master, and the owner key pair it made becomes the owner's."""
    _raw, site = _client(d.get("client"), "webauthn.create")
    owner = _un(d.get("owner_pub"), "the owner's public key")
    if not pubkey.is_p256(owner):
        raise Refused("the owner's public key is not a P-256 key")
    rec_wrap, rec_mark = _recovery(d)

    def work(c):
        if c.execute("SELECT 1 FROM meta WHERE key='owner_pub'").fetchone():
            raise Refused("devices are already set up here: a new device is added by the master, "
                          "or with the recovery code")
        did = _new_device(c, d, site)
        _set_meta(c, "owner_pub", _b64(owner))
        _set_meta(c, "master", did)
        _set_meta(c, "recovery_wrap", rec_wrap)
        _set_meta(c, "recovery_auth", rec_mark)
        return did
    did = sqlbox.write(_db(), work)
    _log.info("devices: %r registered at %s and is the MASTER", d.get("name"), site)
    for scope, key in vault.held_all().items():          # everything open right now gets its keyhole
        note_key(scope, key)
    return {"device": did, **state()}


# ---- proving ---------------------------------------------------------------------
def prove(a: dict) -> dict:
    """A registered device answers a challenge after its fingerprint. This server checks the signature
    itself. What comes back: that device's sealed copy of the owner key, a ticket to hand over keys for two
    minutes, and for the MASTER a pass that works once."""
    raw, site = _client(a.get("client"), "webauthn.get")
    cred = base64.urlsafe_b64encode(_un(a.get("cred"), "the passkey's id")).decode("ascii").rstrip("=")
    rows = [r for r in _live() if r["cred"] == cred]
    if not rows:
        raise Refused("this passkey is not registered here (it may have been removed)")
    dev = rows[0]
    if dev["site"] != site:
        raise Refused(f"this passkey was registered at {dev['site']}, not at {site}")
    auth = _un(a.get("auth"), "what the device signed")
    sig = _un(a.get("sig"), "the device's signature")
    if len(auth) < 37 or auth[:32] != hashlib.sha256(site.encode("utf-8")).digest():
        raise Refused("the device signed for a different address")
    if not auth[32] & 0x01 or not auth[32] & 0x04:
        raise Refused("the device did not check a fingerprint, face or screen lock")
    if not pubkey.signed_by(bytes(dev["pub"]), sig, auth + hashlib.sha256(raw).digest()):
        raise Refused("the signature is not this device's")
    master = _meta("master") == dev["id"]
    now = time.time()
    ticket, mpass = secrets.token_urlsafe(24), secrets.token_urlsafe(24) if master else None
    with _LOCK:
        _TICKETS[ticket] = (dev["id"], now + _TICKET_LIFE)
        if mpass:
            _PASSES[mpass] = ("master", now + _PASS_LIFE)
    return {"device": dev["id"], "name": dev["name"], "master": master, "wrap": _b64(bytes(dev["wrap"])),
            "ticket": ticket, "master_pass": mpass}


def ticket_ok(ticket) -> str:
    """The device a ticket belongs to. A ticket is good for two minutes after a checked fingerprint."""
    now = time.time()
    with _LOCK:
        _sweep(now)
        got = _TICKETS.get(str(ticket or ""))
    if got is None:
        raise Refused("the fingerprint proof has run out: use the fingerprint again")
    if not any(r["id"] == got[0] for r in _live()):
        raise Refused("this device has been removed")
    return got[0]


def use_pass(token, kinds: tuple = ("master",)) -> str:
    """Spend a pass. It works ONCE. Returns its kind ("master" or "recovery")."""
    now = time.time()
    with _LOCK:
        _sweep(now)
        got = _PASSES.get(str(token or ""))
        if got is None or got[0] not in kinds:
            raise Refused("this needs the master device's fingerprint, given just now")
        del _PASSES[str(token)]
    return got[0]


def pass_ok(token) -> bool:
    """True when a master pass was given and is spent here. False when none was given. A wrong or
    run-out one raises Refused."""
    if not token:
        return False
    use_pass(token, ("master",))
    return True


# ---- what the master does ----------------------------------------------------------
def add(d: dict) -> dict:
    """Another device. Needs a master pass, or a recovery pass (then the recovery code is replaced)."""
    _raw, site = _client(d.get("client"), "webauthn.create")
    kind = use_pass(d.get("pass"), ("master", "recovery"))
    rec = _recovery(d) if kind == "recovery" else None
    make_master = bool(d.get("make_master")) or kind == "recovery"   # the code exists to name a new master

    def work(c):
        did = _new_device(c, d, site)
        if make_master:
            _set_meta(c, "master", did)
        if rec:
            _set_meta(c, "recovery_wrap", rec[0])
            _set_meta(c, "recovery_auth", rec[1])
        return did
    did = sqlbox.write(_db(), work)
    _log.info("devices: %r registered at %s%s (allowed by the %s)", d.get("name"), site,
              " and is now the MASTER" if make_master else "", "recovery code" if rec else "master")
    return {"device": did, **state()}


def remove(device_id: str, token) -> dict:
    """Take a device off the list. Its sealed copy of the owner key is destroyed, so its passkey opens
    nothing here any more. The master cannot be removed: it hands the role on first."""
    if not any(r["id"] == device_id for r in _live()):
        raise KeyError(device_id)
    if _meta("master") == device_id:
        raise Refused("this is the master: hand the master role to another device first")
    use_pass(token)
    sqlbox.write(_db(), lambda c: c.execute("UPDATE devices SET gone=?, wrap=x'' WHERE id=?",
                                            (time.time(), device_id)))
    with _LOCK:
        for k in [k for k, v in _TICKETS.items() if v[0] == device_id]:
            del _TICKETS[k]
    _log.info("devices: %s was removed by the master", device_id)
    return state()


def hand_on(device_id: str, token) -> dict:
    """Make another registered device the master."""
    if not any(r["id"] == device_id for r in _live()):
        raise KeyError(device_id)
    use_pass(token)
    sqlbox.write(_db(), lambda c: _set_meta(c, "master", device_id))
    _log.info("devices: the master role was handed to %s", device_id)
    return state()


def recover(auth_b64) -> dict:
    """The recovery code was typed. Its proof is checked here; the answer is the recovery copy of the owner
    key (opened in the browser with the code) and a pass to register one device, which replaces the code."""
    mark = _meta("recovery_auth")
    given = hashlib.sha256(_un(auth_b64, "the recovery proof")).hexdigest()
    if mark is None or not hmac.compare_digest(mark, given):
        time.sleep(1.0)                                   # a wrong code costs a second, every time
        raise Refused("that is not the recovery code")
    token = secrets.token_urlsafe(24)
    with _LOCK:
        _PASSES[token] = ("recovery", time.time() + _PASS_LIFE * 3)
    _log.warning("devices: the RECOVERY CODE was used")
    return {"recovery_wrap": _meta("recovery_wrap"), "pass": token}


# ---- keyholes -------------------------------------------------------------------------
def note_key(scope: str, key: bytes) -> None:
    """A thing's key is being held (it was just opened with its password, or just given one): seal the key
    to the owner so a fingerprint can open it next time. Nothing happens before a first device exists."""
    owner = _meta("owner_pub")
    if owner is None:
        return
    try:                                                  # always made new, so it always fits the key in use
        once, blob = pubkey.seal_to(base64.b64decode(owner), scope, key)
        sqlbox.write(_db(), lambda c: c.execute(
            "INSERT OR REPLACE INTO keyholes (scope, once, blob, made) VALUES (?,?,?,?)",
            (scope, once, blob, time.time())))
        _TROUBLE.pop(scope, None)
    except Exception as ex:                               # noqa: BLE001 - said, never silent; password still works
        _TROUBLE[scope] = f"{type(ex).__name__}: {ex}"
        _log.warning("devices: NO fingerprint keyhole could be added for %s (%s). Its password still opens it.",
                     scope, _TROUBLE[scope])


def drop_keyhole(scope: str) -> None:
    """The password was taken off this thing, or the thing was deleted: its keyhole goes too."""
    sqlbox.write(_db(), lambda c: c.execute("DELETE FROM keyholes WHERE scope=?", (scope,)))
    _TROUBLE.pop(scope, None)


def keyhole(scope: str) -> dict | None:
    """The fingerprint keyhole of one locked thing, or None when it has none yet (it gets one the next time
    it is opened with its password)."""
    rows = sqlbox.read(_db(), "SELECT once, blob FROM keyholes WHERE scope=?", (scope,))
    if not rows:
        return None
    return {"scope": scope, "once": _b64(bytes(rows[0]["once"])), "blob": _b64(bytes(rows[0]["blob"]))}


def wire() -> None:
    """Have the vault tell this file when a key starts being held and when a password is taken off."""
    vault.watch("devices", on_hold=note_key, on_retire=drop_keyhole)


wire()
