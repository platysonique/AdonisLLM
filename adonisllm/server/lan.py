"""Find other AdonisLLM installs on the networks this machine is on.

His order 2026-12-21: «i also want it to be able to find another install of itself on a
network. so that we can make remote usage easily accessible to anyone.»

How it finds one: every AdonisLLM answers GET /health with {"service": "adonisllm"}. This
asks that one question of every address on each network this machine is joined to (the
home network, a hotspot, virtual machines) and of every machine on his Tailscale network
that is switched on. An address that answers with that word is an install; it is then asked
what it is running. Nothing has to be set up on the other machine, except that it listens
on the network and not only on itself.

Never a silent "none found": the answer says which networks were asked, how many addresses,
and what could not be asked and why.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import shutil

import httpx

_SKIP = ("lo", "docker", "br-", "veth")     # this machine itself and container plumbing
_AT_ONCE = 128                              # addresses asked at the same time
_WAIT = httpx.Timeout(1.5, connect=0.6)     # a machine on the same network answers in milliseconds


def _kind(ifname: str) -> str:
    if ifname.startswith("tailscale"):
        return "Tailscale"
    if ifname.startswith("virbr"):
        return "virtual machines"
    if ifname.startswith("wl"):
        return "Wi-Fi"
    return "wired network"


async def _run(*argv: str, timeout: float = 6.0) -> str:
    proc = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return out.decode("utf-8", "replace")


async def my_addresses() -> tuple[list[dict], list[str]]:
    """(the addresses this machine has, what could not be read)."""
    if not shutil.which("ip"):
        return [], ["this machine's network addresses could not be read: the `ip` program is missing"]
    try:
        rows = json.loads(await _run("ip", "-j", "-4", "addr", "show"))
    except Exception as e:
        return [], [f"this machine's network addresses could not be read: {type(e).__name__}: {e}"]
    out = []
    for r in rows:
        name = r.get("ifname") or ""
        if name.startswith(_SKIP):
            continue
        for a in r.get("addr_info") or []:
            if a.get("family") == "inet" and a.get("local"):
                out.append({"network": name, "kind": _kind(name), "address": a["local"],
                            "prefix": int(a.get("prefixlen") or 32)})
    return out, []


async def _tailscale_peers() -> tuple[list[dict], list[str]]:
    if not shutil.which("tailscale"):
        return [], []
    try:
        st = json.loads(await _run("tailscale", "status", "--json"))
    except Exception as e:
        return [], [f"Tailscale could not be asked for its machines: {type(e).__name__}: {e}"]
    out = []
    for p in (st.get("Peer") or {}).values():
        if not p.get("Online"):
            continue
        for ip in p.get("TailscaleIPs") or []:
            if ":" not in ip:
                out.append({"address": ip, "name": p.get("HostName") or "", "kind": "Tailscale"})
    return out, []


def _neighbours(addr: dict) -> list[str]:
    """The other addresses on that network. A network wider than 254 addresses is asked
    only in the 254 around this machine: asking tens of thousands is not a quick look."""
    if addr["prefix"] >= 31:
        return []
    net = ipaddress.ip_network(f"{addr['address']}/{max(addr['prefix'], 24)}", strict=False)
    return [str(h) for h in net.hosts() if str(h) != addr["address"]]


async def _ask(client: httpx.AsyncClient, gate: asyncio.Semaphore, ip: str, port: int,
               kind: str, name: str) -> dict | None:
    base = f"http://{ip}:{port}"
    async with gate:
        try:
            r = await client.get(base + "/health")
            if r.status_code != 200 or (r.json() or {}).get("service") != "adonisllm":
                return None
        except Exception:
            return None
        found = {"address": ip, "port": port, "kind": kind, "name": name,
                 "console": base + "/ui", "api": base + "/v1",
                 "version": (r.json() or {}).get("version"), "gpu": None, "vram_mb": None,
                 "key_needed": None, "running": [], "note": ""}
        try:
            s = (await client.get(base + "/admin/server")).json()
            found.update(gpu=s.get("gpu"), vram_mb=s.get("vram_mb"),
                         key_needed=bool(s.get("api_key_required")))
            engines = (await client.get(base + "/admin/engines")).json().get("engines") or []
            for e in engines:
                if e.get("loaded_model"):
                    names = e.get("serving_ids") or [e.get("serving_id") or
                                                     str(e["loaded_model"]).split("/")[-1]]
                    found["running"].append({"names": names, "prosys": e.get("prosys"),
                                             "remembers": e.get("loaded_ctx")})
        except Exception as e:
            found["note"] = f"it answered, but would not say what it is running ({type(e).__name__})"
        return found


async def find(port: int = 11500) -> dict:
    mine, problems = await my_addresses()
    peers, p2 = await _tailscale_peers()
    problems += p2
    own = {a["address"] for a in mine}
    todo: dict[str, tuple[str, str]] = {}            # address -> (kind, name)
    networks = []
    for a in mine:
        n = _neighbours(a)
        if n:
            networks.append({"network": a["network"], "kind": a["kind"], "from": a["address"],
                             "asked": len(n), "narrowed": a["prefix"] < 24})
        for ip in n:
            todo.setdefault(ip, (a["kind"], ""))
    if peers:
        networks.append({"network": "tailscale", "kind": "Tailscale", "from": "",
                         "asked": len([p for p in peers if p["address"] not in own]),
                         "narrowed": False})
    for p in peers:
        if p["address"] not in own:
            todo[p["address"]] = ("Tailscale", p["name"])
    gate = asyncio.Semaphore(_AT_ONCE)
    async with httpx.AsyncClient(timeout=_WAIT) as client:
        got = await asyncio.gather(*[_ask(client, gate, ip, port, k, nm)
                                     for ip, (k, nm) in todo.items()])
    return {"found": [g for g in got if g], "asked": len(todo), "port": port,
            "networks": networks, "problems": problems}


async def here(port: int, listening_on: str) -> dict:
    """How another device reaches THIS install: one address per network it is on."""
    mine, problems = await my_addresses()
    local_only = listening_on in ("127.0.0.1", "localhost", "::1")
    return {"local_only": local_only, "listening_on": listening_on, "port": port,
            "addresses": [{"kind": a["kind"], "network": a["network"], "address": a["address"],
                           "console": f"http://{a['address']}:{port}/ui",
                           "api": f"http://{a['address']}:{port}/v1"} for a in mine],
            "problems": problems}
