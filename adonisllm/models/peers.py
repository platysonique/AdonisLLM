"""Enrolled peer servers, and the models they hold — surfaced on the Models page.

Phase 2 of the fleet: any AdonisLLM you enroll shows its models on this one's Models
page, grouped under that machine's name — generalising how the remote engine's already appear,
but with NOTHING hardwired to one person's network. A fresh install has an empty peer
list, so this changes nothing until the owner enrols a peer (Remote Setup, Phase 3).

How it stays safe for everyone:
  - The list lives in run/peers.json and starts empty. No IP, host, or user is baked in.
  - Peer models are shown for reference only; they are NOT added to /v1/models (which
    routes and loads), because this machine cannot load another machine's file yet
    (remote load is Phase 4). Each carries remote_peer=True and loadable=False so the
    console shows them without offering a Start button that would fail.
  - A peer that is slow or down is skipped (short timeout, caught per peer); it never
    breaks the Models page.
"""
from __future__ import annotations

import json

import httpx

from ..config import get_settings

PEERS_FILE = "peers.json"
_QUERY_TIMEOUT = 8.0                     # a down peer must not stall the page
_BRIEF = "/admin/models/brief"          # the light list built for peers (not /admin/models)


def _path():
    return get_settings().run_dir / PEERS_FILE


def get_peers() -> list[dict]:
    """[{name, base_url}, ...] — empty on a fresh install."""
    try:
        d = json.loads(_path().read_text("utf-8"))
    except (OSError, ValueError):
        return []
    peers = d.get("peers") if isinstance(d, dict) else None
    return [p for p in peers if isinstance(p, dict) and p.get("name") and p.get("base_url")] \
        if isinstance(peers, list) else []


def _save(peers: list[dict]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"peers": peers}, indent=2), "utf-8")


def _clean_base(base_url: str) -> str:
    """Trim trailing slashes without a regex (house law)."""
    return (base_url or "").strip().rstrip("/")


def add_peer(name: str, base_url: str) -> list[dict]:
    name, base = (name or "").strip(), _clean_base(base_url)
    if not name or not base:
        raise ValueError("a peer needs both a name and a base_url")
    peers = [p for p in get_peers() if p["name"] != name]      # replace same-named
    peers.append({"name": name, "base_url": base})
    _save(peers)
    return peers


def remove_peer(name: str) -> list[dict]:
    peers = [p for p in get_peers() if p["name"] != (name or "").strip()]
    _save(peers)
    return peers


def _reshape(row: dict, peer_name: str) -> dict:
    """One model dict from a peer, seen from HERE: it lives on the peer, is not loaded
    here, and cannot be started here yet. Its own capabilities (text/vision/…) carry
    over; its load state does not."""
    row = dict(row)
    row["location"] = peer_name          # the peer's "this machine" IS this peer, to us
    row["loaded_on"] = None
    row["remote_peer"] = True
    row["loadable"] = False
    row["from_peer"] = peer_name
    return row


async def peer_models() -> list[dict]:
    """Every enrolled peer's models, each tagged with its machine name. Peers that do
    not answer in time are skipped; the list is empty when none are enrolled."""
    peers = get_peers()
    if not peers:
        return []
    out: list[dict] = []
    async with httpx.AsyncClient(timeout=_QUERY_TIMEOUT) as client:
        for p in peers:
            try:
                r = await client.get(f"{p['base_url']}{_BRIEF}")
                data = r.json() if r.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                continue                 # a down/slow peer never breaks the page
            for row in (data.get("models") or []):
                if isinstance(row, dict) and row.get("id"):
                    out.append(_reshape(row, p["name"]))
    return out
