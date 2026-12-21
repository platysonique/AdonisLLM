"""PUBLIC-KEY work for the fingerprint unlock (his order 2026-12-21: «is there any way to add bluetooth
biometric unlocking?», then «BUILD AWAY»).

Two things the server must do itself, and no more:

1. CHECK A PROOF. A registered device signs a fresh challenge after the fingerprint; the server checks that
   signature against the device's public key. This is what lets the server know the master is the master
   («A page cannot simply claim to be the master»).

2. ADD A KEYHOLE. When a locked thing is opened with its password, its key is sealed a second time TO the
   owner's public key. Sealing needs only the public key, so it happens with no fingerprint present. Opening
   that second seal needs the owner's private key, which this server never has: it is kept sealed under each
   device's own secret and is opened in the browser, after the fingerprint.

The curve is P-256 and the forms are the ones every browser speaks (SPKI for public keys, ECDH, HKDF-SHA256,
AES-256-GCM), so the browser's built-in crypto opens what is sealed here. The machine's own OpenSSL library
does the work, the same one brain/vault.py already uses; nothing is installed.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import hmac

from . import vault

_EVP_PKEY_EC = 408
_NID_P256 = 415
_lib = None


def _crypto():
    global _lib
    if _lib is None:
        name = ctypes.util.find_library("crypto")
        if not name:
            raise vault.VaultError("this machine has no OpenSSL library")
        lib = ctypes.CDLL(name)
        vp, cp, ci, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
        ubp = ctypes.POINTER(ctypes.c_ubyte)
        lib.d2i_PUBKEY.restype = vp
        lib.d2i_PUBKEY.argtypes = [vp, ctypes.POINTER(ubp), ctypes.c_long]
        lib.i2d_PUBKEY.restype = ci
        lib.i2d_PUBKEY.argtypes = [vp, ctypes.POINTER(ubp)]
        lib.EVP_PKEY_free.argtypes = [vp]
        lib.EVP_PKEY_CTX_new_id.restype = vp
        lib.EVP_PKEY_CTX_new_id.argtypes = [ci, vp]
        lib.EVP_PKEY_CTX_new.restype = vp
        lib.EVP_PKEY_CTX_new.argtypes = [vp, vp]
        lib.EVP_PKEY_CTX_free.argtypes = [vp]
        lib.EVP_PKEY_keygen_init.argtypes = [vp]
        lib.EVP_PKEY_CTX_set_ec_paramgen_curve_nid.argtypes = [vp, ci]
        lib.EVP_PKEY_keygen.argtypes = [vp, ctypes.POINTER(vp)]
        lib.EVP_PKEY_derive_init.argtypes = [vp]
        lib.EVP_PKEY_derive_set_peer.argtypes = [vp, vp]
        lib.EVP_PKEY_derive.argtypes = [vp, cp, ctypes.POINTER(sz)]
        lib.EVP_MD_CTX_new.restype = vp
        lib.EVP_MD_CTX_free.argtypes = [vp]
        lib.EVP_sha256.restype = vp
        lib.EVP_DigestVerifyInit.argtypes = [vp, vp, vp, vp, vp]
        lib.EVP_DigestVerify.argtypes = [vp, cp, sz, cp, sz]
        lib.CRYPTO_free.argtypes = [vp, cp, ci]
        _lib = lib
    return _lib


def _load(spki: bytes):
    """A public key from its SPKI form. Raises ValueError when the bytes are not a public key."""
    lib = _crypto()
    buf = (ctypes.c_ubyte * len(spki)).from_buffer_copy(spki)
    p = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
    key = lib.d2i_PUBKEY(None, ctypes.byref(p), len(spki))
    if not key:
        raise ValueError("that is not a public key")
    return key


def _spki(key) -> bytes:
    lib = _crypto()
    out = ctypes.POINTER(ctypes.c_ubyte)()
    n = lib.i2d_PUBKEY(key, ctypes.byref(out))
    if n <= 0:
        raise vault.VaultError("OpenSSL could not write a public key")
    try:
        return bytes(out[:n])
    finally:
        lib.CRYPTO_free(out, b"pubkey.py", 0)


def signed_by(spki: bytes, signature: bytes, message: bytes) -> bool:
    """True when `signature` over `message` (SHA-256) was made by the private half of this public key.
    Works for the two kinds a passkey uses: P-256 (signature in DER) and RSA."""
    lib = _crypto()
    try:
        key = _load(spki)
    except ValueError:
        return False
    ctx = lib.EVP_MD_CTX_new()
    try:
        if not ctx or lib.EVP_DigestVerifyInit(ctx, None, lib.EVP_sha256(), None, key) != 1:
            return False
        return lib.EVP_DigestVerify(ctx, signature, len(signature), message, len(message)) == 1
    finally:
        if ctx:
            lib.EVP_MD_CTX_free(ctx)
        lib.EVP_PKEY_free(key)


def hkdf(secret: bytes, salt: bytes, info: bytes, n: int = 32) -> bytes:
    """HKDF-SHA256 (RFC 5869), the same derivation the browser's crypto does."""
    prk = hmac.new(salt or b"\x00" * 32, secret, hashlib.sha256).digest()
    out, block, i = b"", b"", 1
    while len(out) < n:
        block = hmac.new(prk, block + info + bytes([i]), hashlib.sha256).digest()
        out += block
        i += 1
    return out[:n]


_INFO = b"adonisllm keyhole v1|"


def seal_to(owner_spki: bytes, scope: str, key: bytes) -> tuple[bytes, bytes]:
    """Seal `key` TO the owner's public key: (one-time public key, sealed copy). Only the owner's private
    key opens it. A fresh one-time key pair is made for every seal and its private half is thrown away."""
    lib = _crypto()
    owner = _load(owner_spki)
    gen = lib.EVP_PKEY_CTX_new_id(_EVP_PKEY_EC, None)
    once = ctypes.c_void_p()
    ctx = None
    try:
        ok = gen and lib.EVP_PKEY_keygen_init(gen) == 1
        ok = ok and lib.EVP_PKEY_CTX_set_ec_paramgen_curve_nid(gen, _NID_P256) == 1
        ok = ok and lib.EVP_PKEY_keygen(gen, ctypes.byref(once)) == 1
        if not ok:
            raise vault.VaultError("OpenSSL could not make a one-time key")
        ctx = lib.EVP_PKEY_CTX_new(once, None)
        n = ctypes.c_size_t(0)
        ok = ctx and lib.EVP_PKEY_derive_init(ctx) == 1 and lib.EVP_PKEY_derive_set_peer(ctx, owner) == 1
        ok = ok and lib.EVP_PKEY_derive(ctx, None, ctypes.byref(n)) == 1
        if not ok:
            raise ValueError("the owner's public key is not a P-256 key")
        buf = ctypes.create_string_buffer(n.value)
        if lib.EVP_PKEY_derive(ctx, buf, ctypes.byref(n)) != 1:
            raise vault.VaultError("OpenSSL could not agree on a key")
        once_spki = _spki(once)
        wrap = hkdf(buf.raw[:n.value], once_spki, _INFO + scope.encode("utf-8"))
        return once_spki, vault.seal(wrap, key, scope.encode("utf-8"))
    finally:
        if ctx:
            lib.EVP_PKEY_CTX_free(ctx)
        if gen:
            lib.EVP_PKEY_CTX_free(gen)
        if once:
            lib.EVP_PKEY_free(once)
        lib.EVP_PKEY_free(owner)


def is_key(spki: bytes) -> bool:
    """True when these bytes are a public key this server can check signatures with."""
    try:
        key = _load(spki)
    except ValueError:
        return False
    _crypto().EVP_PKEY_free(key)
    return True


def is_p256(spki: bytes) -> bool:
    """True when these bytes are a P-256 public key a keyhole can be sealed to."""
    try:
        seal_to(spki, "check", b"\x00" * 32)
        return True
    except (ValueError, vault.VaultError):
        return False
