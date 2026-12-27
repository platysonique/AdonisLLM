"""Watch GitHub for updates, and take one in with a click (his order 2026-12-26: «a thing that will watch for
github updates, then pop up a thing on the screen that says "update available" then you click it, and it just
autoupdates and live loads plus refreshes the page»).

Two things only:

  check()   asks GitHub what the branch this install follows holds now, and says how many changes it is behind.
  apply()   takes those changes in (git's fast-forward: it refuses, and changes nothing, when this install has
            edits of its own that would be written over), then loads the new code into the RUNNING server with
            server/hot.py: no restart, the loaded model stays loaded.

The page asks check() when it is opened and each time it is come back to; it never asks on a timer.
What a click cannot do is said in the answer, not hidden: a changed file that hot.py cannot load without a restart
is named in `needs_restart`, and a change to what the package is installed with (pyproject.toml) is named too.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

from . import hot

REPO = Path(__file__).resolve().parent.parent.parent


def _git(*args: str, timeout: float = 60.0) -> tuple[bool, str]:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")          # never stops to ask for a name or password
    try:
        r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    return r.returncode == 0, (r.stdout if r.returncode == 0 else (r.stderr or r.stdout)).strip()


def _check() -> dict:
    if not (REPO / ".git").exists():
        return {"ok": False, "available": False, "why": "this install is not a copy from GitHub (no git folder), so there is nothing to compare"}
    ok, upstream = _git("rev-parse", "--abbrev-ref", "@{u}")
    if not ok:
        return {"ok": False, "available": False, "why": "this copy follows no branch on GitHub"}
    remote = upstream.split("/", 1)[0]
    ok, out = _git("fetch", "--quiet", remote)
    if not ok:
        return {"ok": False, "available": False, "follows": upstream, "why": "GitHub could not be reached: " + out[:200]}
    ok, n = _git("rev-list", "--count", "HEAD..@{u}")
    behind = int(n) if ok and n.isdigit() else 0
    changes: list[str] = []
    restart_or_install: list[str] = []
    if behind:
        ok, log = _git("log", "--format=%s", "-n", "20", "HEAD..@{u}")
        changes = [line for line in log.splitlines() if line.strip()] if ok else []
        ok, names = _git("diff", "--name-only", "HEAD..@{u}")
        if ok and "pyproject.toml" in names.splitlines():
            restart_or_install.append("pyproject.toml changed: what the package is installed with may need installing again")
    return {"ok": True, "available": behind > 0, "behind": behind, "changes": changes, "follows": upstream,
            "notes": restart_or_install}


async def check() -> dict:
    return await asyncio.to_thread(_check)


async def apply(wait: float = 600.0) -> dict:
    before = await asyncio.to_thread(_check)
    if not before.get("ok"):
        return {"ok": False, "why": before.get("why", "the check failed")}
    if not before.get("available"):
        return {"ok": True, "pulled": 0, "why": "already up to date"}
    ok, out = await asyncio.to_thread(_git, "pull", "--ff-only", "--quiet", timeout=180.0)
    if not ok:
        return {"ok": False, "pulled": 0, "why": "the update was not taken in, nothing was changed: " + out[:400]}
    loaded = await hot.load(wait=wait)
    return {"ok": bool(loaded.get("ok")), "pulled": before["behind"], "changes": before.get("changes", []),
            "notes": before.get("notes", []), "load": loaded,
            "needs_restart": loaded.get("needs_restart", []),
            "why": "" if loaded.get("ok") else "the update is on disk but was not loaded: " + str(loaded.get("why", ""))}
