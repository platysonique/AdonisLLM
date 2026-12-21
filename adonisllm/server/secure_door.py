"""THE ENCRYPTED DOOR (his order 2026-12-21: «if we could do e2e encryption for communication on a network
that would be great as well. if its fast...»).

A second way in, beside the plain one: everything between another device and this machine travels
encrypted (TLS 1.2 or newer, the same thing https is), and is handed to the server on this machine itself.
The plain door (11500) is not changed, so nothing that uses it today breaks.

It runs as its own small process: python -m adonisllm.server.secure_door [--port 11543] [--to 11500].
The certificate is made here once (run/tls/), by this machine's own openssl. It is self-made, so a browser
warns the first time; the fingerprint shown in the console is what to compare it with.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import socket
import ssl
import subprocess
from pathlib import Path

from ..config import ROOT

PORT = 11543
_CHUNK = 256 * 1024


def tls_dir() -> Path:
    d = ROOT / "run" / "tls"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_cert(addresses: list[str] | None = None) -> tuple[Path, Path]:
    d = tls_dir()
    cert, key = d / "cert.pem", d / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    names = ["DNS:localhost", "DNS:" + socket.gethostname(), "IP:127.0.0.1"]
    names += ["IP:" + a for a in (addresses or []) if a and a != "127.0.0.1"]
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-sha256",
         "-days", "3650", "-nodes", "-keyout", str(key), "-out", str(cert),
         "-subj", "/CN=AdonisLLM on " + socket.gethostname(), "-addext", "subjectAltName=" + ",".join(names)],
        check=True, capture_output=True, timeout=60)
    key.chmod(0o600)
    return cert, key


def fingerprint() -> str | None:
    """SHA-256 of the certificate, the way a browser shows it."""
    cert = tls_dir() / "cert.pem"
    if not cert.exists():
        return None
    hexed = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest().upper()
    return ":".join(hexed[i:i + 2] for i in range(0, len(hexed), 2))


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(_CHUNK)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, ssl.SSLError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def serve(port: int, to: int, host: str = "0.0.0.0") -> None:
    from . import lan
    found, _problems = await lan.my_addresses()
    cert, key = ensure_cert([a["address"] for a in found])
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(cert), str(key))

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            up_r, up_w = await asyncio.open_connection("127.0.0.1", to)
        except OSError:
            writer.close()
            return
        await asyncio.gather(_pipe(reader, up_w), _pipe(up_r, writer))

    server = await asyncio.start_server(handle, host, port, ssl=ctx)
    print(f"encrypted door open on {host}:{port} -> 127.0.0.1:{to}  fingerprint {fingerprint()}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--to", type=int, default=11500)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    asyncio.run(serve(a.port, a.to, a.host))
