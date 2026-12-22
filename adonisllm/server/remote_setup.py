"""Remote Setup — enrol another machine into the fleet (Phase 3).

A friendly path to put AdonisLLM on another computer on your network and link it to
this one. Built for anyone: nothing here is wired to one person's machines, and the
only outward action is an SSH reach-check to a host the owner names.

What is DEFINED and built here:
  - preflight(host, port): a read-only check that the remote is reachable and speaking
    SSH, so the owner knows the connection will work before anything is installed.
  - the three-way SSH gate and the Remote Setup section live in the console UI.
  - once a remote is itself running AdonisLLM, link_to_self enrols it as a peer
    (Phase 2), so its models surface here.

What is NOT defined yet (left out on purpose, see the official doc): HOW the AdonisLLM
code reaches a fresh remote — copied from this machine, pulled from a public release,
or an installer URL — is an owner decision that sets the security root, so no install
transport is guessed here. The installer that runs over SSH is added once that is set.

SSH uses the system `ssh` client (same as engines/remote.py); no new dependency.
"""
from __future__ import annotations

import asyncio

_PREFLIGHT_TIMEOUT = 5.0


async def preflight(host: str, port: int = 22) -> dict:
    """Read-only: can this machine reach host:port, and does it answer like SSH?
    Never logs in, never changes anything on the remote."""
    host = (host or "").strip()
    if not host:
        return {"host": host, "port": port, "reachable": False, "ssh": False,
                "note": "no host given"}
    try:
        fut = asyncio.open_connection(host, port)
        reader, writer = await asyncio.wait_for(fut, timeout=_PREFLIGHT_TIMEOUT)
    except (OSError, asyncio.TimeoutError) as e:
        return {"host": host, "port": port, "reachable": False, "ssh": False,
                "note": f"could not reach {host}:{port} ({type(e).__name__}) — "
                        "is the machine on, and is SSH open on this port?"}
    banner = ""
    try:                                   # SSH servers send a version banner first
        line = await asyncio.wait_for(reader.readline(), timeout=_PREFLIGHT_TIMEOUT)
        banner = line.decode("utf-8", "replace").strip()
    except (OSError, asyncio.TimeoutError):
        banner = ""
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass
    is_ssh = banner.startswith("SSH-")
    return {"host": host, "port": port, "reachable": True, "ssh": is_ssh,
            "banner": banner if is_ssh else "",
            "note": "reachable and speaking SSH" if is_ssh
                    else f"reachable, but {host}:{port} did not answer like an SSH "
                         "server — check the port, or that openssh-server is installed"}


def link_to_self(name: str, base_url: str) -> list[dict]:
    """Enrol a remote that is already running AdonisLLM as a peer (Phase 2), so its
    models surface here. The security hierarchy (master) is the existing one."""
    from ..models import peers
    return peers.add_peer(name, base_url)
