"""LOCK AND KEY for what AdonisLLM keeps on disk (his order 2026-12-21: «chat threads that can be encrypted
and password protected» and, of the memory, «Also encrypted and password protected»).

A password is never stored. It is stretched into a 256-bit key (scrypt, a random salt per thing locked),
and each record is sealed with AES-256-GCM: unreadable without the key, and a changed byte or a wrong key
is detected, never returned as garbage. The cipher is the machine's own OpenSSL library (the one Python's
https already uses), reached directly, so nothing has to be downloaded or installed.

A key lives only in this process's memory, from unlock until lock or until the server stops.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import secrets
import threading

_CHECK = b"adonisllm-vault-v1"
_SCRYPT = {"n": 2 ** 15, "r": 8, "p": 1, "maxmem": 128 * 1024 * 1024, "dklen": 32}
_lib = None
_KEYS: dict[str, bytes] = {}          # scope ("bank:CLINE", "thread:t-12ab") -> key, while unlocked
_LOCK = threading.Lock()


class VaultError(Exception):
    """The machine cannot encrypt (no OpenSSL library)."""


class WrongPassword(Exception):
    """The password does not open it, or the record was changed on disk."""


class Locked(Exception):
    """It is password protected and has not been unlocked since the server started."""


def _crypto():
    global _lib
    if _lib is None:
        name = ctypes.util.find_library("crypto")
        if not name:
            raise VaultError("this machine has no OpenSSL library to encrypt with")
        lib = ctypes.CDLL(name)
        vp, ip, cp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p
        lib.EVP_CIPHER_CTX_new.restype = vp
        lib.EVP_aes_256_gcm.restype = vp
        lib.EVP_CIPHER_CTX_free.argtypes = [vp]
        lib.EVP_CIPHER_CTX_ctrl.argtypes = [vp, ctypes.c_int, ctypes.c_int, vp]
        for fn in ("EVP_EncryptInit_ex", "EVP_DecryptInit_ex"):
            getattr(lib, fn).argtypes = [vp, vp, vp, cp, cp]
        for fn in ("EVP_EncryptUpdate", "EVP_DecryptUpdate"):
            getattr(lib, fn).argtypes = [vp, vp, ip, cp, ctypes.c_int]
        for fn in ("EVP_EncryptFinal_ex", "EVP_DecryptFinal_ex"):
            getattr(lib, fn).argtypes = [vp, vp, ip]
        _lib = lib
    return _lib


def _gcm(key: bytes, nonce: bytes, data: bytes, aad: bytes, tag: bytes | None) -> tuple[bytes, bytes]:
    """AES-256-GCM. tag None = seal (returns ciphertext, tag); tag given = open (returns plaintext, b"")."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("key is 32 bytes, nonce is 12")
    lib, seal = _crypto(), tag is None
    init, update, final = ((lib.EVP_EncryptInit_ex, lib.EVP_EncryptUpdate, lib.EVP_EncryptFinal_ex) if seal else
                           (lib.EVP_DecryptInit_ex, lib.EVP_DecryptUpdate, lib.EVP_DecryptFinal_ex))
    ctx = lib.EVP_CIPHER_CTX_new()
    if not ctx:
        raise VaultError("OpenSSL gave no cipher")
    try:
        n = ctypes.c_int(0)
        out = ctypes.create_string_buffer(len(data) + 32)
        ok = init(ctx, lib.EVP_aes_256_gcm(), None, None, None) == 1
        ok = ok and lib.EVP_CIPHER_CTX_ctrl(ctx, 0x9, 12, None) == 1            # nonce length
        ok = ok and init(ctx, None, None, key, nonce) == 1
        if ok and aad:
            ok = update(ctx, None, ctypes.byref(n), aad, len(aad)) == 1
        ok = ok and update(ctx, out, ctypes.byref(n), data, len(data)) == 1
        if not ok:
            raise VaultError("OpenSSL refused the cipher set-up")
        done = n.value
        if not seal:
            tbuf = ctypes.create_string_buffer(tag, 16)
            if lib.EVP_CIPHER_CTX_ctrl(ctx, 0x11, 16, tbuf) != 1:               # the tag to check against
                raise VaultError("OpenSSL refused the tag")
        tail = ctypes.create_string_buffer(32)
        if final(ctx, tail, ctypes.byref(n)) != 1:
            if seal:
                raise VaultError("OpenSSL could not finish sealing")
            raise WrongPassword("wrong password, or the record was changed on disk")
        body = out.raw[:done] + tail.raw[:n.value]
        if not seal:
            return body, b""
        tbuf = ctypes.create_string_buffer(16)
        if lib.EVP_CIPHER_CTX_ctrl(ctx, 0x10, 16, tbuf) != 1:                   # read the tag out
            raise VaultError("OpenSSL gave no tag")
        return body, tbuf.raw
    finally:
        lib.EVP_CIPHER_CTX_free(ctx)


def seal(key: bytes, plain: bytes, aad: bytes = b"") -> bytes:
    """nonce (12) + ciphertext + tag (16). A fresh random nonce every time."""
    nonce = secrets.token_bytes(12)
    ct, tag = _gcm(key, nonce, plain, aad, None)
    return nonce + ct + tag


def unseal(key: bytes, blob: bytes, aad: bytes = b"") -> bytes:
    if len(blob) < 28:
        raise WrongPassword("the record is too short to be a sealed one")
    return _gcm(key, blob[:12], blob[12:-16], aad, blob[-16:])[0]


def new_salt() -> bytes:
    return secrets.token_bytes(16)


def key_from(password: str, salt: bytes) -> bytes:
    if not password:
        raise ValueError("an empty password protects nothing")
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)


def check_blob(key: bytes) -> bytes:
    """Kept beside the salt: opening it proves a password is the right one without storing the password."""
    return seal(key, _CHECK)


def right_key(key: bytes, chk: bytes) -> bool:
    try:
        return unseal(key, chk) == _CHECK
    except WrongPassword:
        return False


# ---- keys held while unlocked ----------------------------------------------
# Watchers (brain/devices.py is the one there is): told when a key starts being held, which is the only
# moment a second keyhole for the fingerprint can be added, and told when a password is taken off for good.
# A watcher failing never stops an unlock: it is said in the log and the unlock goes on.
_ON_HOLD: dict = {}
_ON_RETIRE: dict = {}


def watch(name: str, on_hold=None, on_retire=None) -> None:
    if on_hold is not None:
        _ON_HOLD[name] = on_hold
    if on_retire is not None:
        _ON_RETIRE[name] = on_retire


def _tell(watchers: dict, *args) -> None:
    for name, fn in list(watchers.items()):
        try:
            fn(*args)
        except Exception as ex:                       # noqa: BLE001 - an unlock must not fail on this
            import logging
            logging.getLogger("adonisllm").warning("vault watcher %r failed: %s: %s", name, type(ex).__name__, ex)


def hold(scope: str, key: bytes) -> None:
    with _LOCK:
        _KEYS[scope] = key
    _tell(_ON_HOLD, scope, key)


def drop(scope: str) -> None:
    with _LOCK:
        _KEYS.pop(scope, None)


def retire(scope: str) -> None:
    """The password is taken OFF this thing (not merely locked): its key is dropped and watchers are told,
    so no keyhole is left behind for a key that no longer seals anything."""
    drop(scope)
    _tell(_ON_RETIRE, scope)


def held_all() -> dict[str, bytes]:
    with _LOCK:
        return dict(_KEYS)


def drop_all() -> int:
    """Lock everything that is open. Returns how many keys were thrown away."""
    with _LOCK:
        n = len(_KEYS)
        _KEYS.clear()
    return n


def held(scope: str) -> bytes | None:
    with _LOCK:
        return _KEYS.get(scope)
