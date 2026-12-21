"""Load code updates without restarting (his order 2026-12-20: «make adonisllm able to load code updates
without actually restarting»).

A restart stops the model's own processes, so every code change cost him a model reload. This file takes a
change into the RUNNING server instead: the loaded model, its processes, its slots and every conversation
fold stay exactly as they are.

What one load does, in order, with nothing else running in between:

  1. WHAT CHANGED   every source file of the package whose date differs from when it was last loaded, plus
                    every loaded module that copied a name out of one of those (`from x import name`).
  2. CHECK FIRST    every changed file is compiled before anything is touched. A file that does not compile
                    stops the load there: the server keeps running the code it had.
  3. LOAD           each module is run again in place. What a module REMEMBERS is carried across: a name
                    the module starts empty ({} [] set() None-with-`global`, a Lock, a deque ...) keeps the
                    value it holds now; everything else (functions, classes, tables written out in the
                    code) takes the new value. A module can also name what it keeps in `__keep__`.
  4. LIVE OBJECTS   objects made from a class that was reloaded (the engines and their model processes'
                    handles above all) are moved onto the new class, so their methods are the new code and
                    their state is untouched.
  5. ROUTES         when the server's own file changed, its routes are built again and swapped into the app
                    that is serving. State the routes keep between requests lives in keep() below.
  6. UNDO           anything failing in 3-5 puts every module, object and route back as it was, and says why.

It waits for a quiet moment first: no request being answered, no model test running, nothing registered as
busy. It never cuts an answer in half.

What it cannot load (these still need a restart, and status() names them when they changed):
this file, the package's start-up files, and anything a running model process was started with.
"""
from __future__ import annotations

import ast
import asyncio
import gc
import importlib
import logging
import os
import sys
import time
import enum
from pathlib import Path

log = logging.getLogger("adonisllm")

PKG = __name__.split(".")[0]
PKG_DIR = Path(__file__).resolve().parent.parent
NEEDS_RESTART = {f"{PKG}.server.hot", f"{PKG}.__main__", f"{PKG}"}

_LIVE_APP = None                    # the app object the web server is serving
_APP_MODULE = f"{PKG}.server.app"
_SEEN: dict[str, float] = {}        # source file -> its date when last loaded
_STARTED = 0.0
_INFLIGHT = 0
_KEPT: dict[str, object] = {}       # state the routes keep between requests, by name
_BUSY: dict[str, object] = {}       # name -> callable returning a reason (str) or None
_HISTORY: list[dict] = []
_LOADING = False

_STATE_CALLS = {"Lock", "RLock", "Event", "Semaphore", "BoundedSemaphore", "Condition", "Queue", "LifoQueue",
                "PriorityQueue", "deque", "defaultdict", "OrderedDict", "Counter", "WeakValueDictionary",
                "WeakKeyDictionary", "WeakSet", "count"}
_EMPTY = {"{}", "[]", "set()", "dict()", "list()"}


# ------------------------------------------------------------------ what the server calls
def keep(name: str, default):
    """State a route keeps between requests (a conversation's fold, a running task). The same object comes
    back after the routes are built again."""
    return _KEPT.setdefault(name, default)


def busy_when(name: str, check) -> None:
    """Register a check that returns a reason while a load must wait, or None."""
    _BUSY[name] = check


class InFlight:
    """Counts the requests being answered, so a load can wait for none. The load's own requests don't count."""
    QUIET = ("/admin/code",)

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        global _INFLIGHT
        if scope.get("type") != "http" or str(scope.get("path", "")).startswith(self.QUIET):
            return await self.app(scope, receive, send)
        _INFLIGHT += 1
        try:
            await self.app(scope, receive, send)
        finally:
            _INFLIGHT -= 1


def adopt(app):
    """Called at the end of create_app. The first app is the one being served; a later one is a rebuild that
    load() swaps into it."""
    global _LIVE_APP, _STARTED
    if _LIVE_APP is None:
        _LIVE_APP = app
        _STARTED = time.time()
        _SEEN.update(_dates())
    return app


# ------------------------------------------------------------------ what changed
def _dates() -> dict[str, float]:
    out = {}
    for f in PKG_DIR.rglob("*.py"):
        if ".bak" in f.name or "__pycache__" in f.parts:
            continue
        try:
            out[str(f)] = f.stat().st_mtime
        except OSError:
            pass
    return out


def _module_of(path: str) -> str:
    rel = Path(path).relative_to(PKG_DIR.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _changed_files() -> list[str]:
    now = _dates()
    return sorted(p for p, m in now.items() if _SEEN.get(p) != m)


def _copies_from(modname: str) -> set[str]:
    """Modules this module copied names out of at its top level (`from x import name`). Those copies go stale
    when x is loaded again, so this module must be loaded again too. A module taken whole (`import x`,
    `from pkg import x`) and an import inside a function need nothing: they see the new code by themselves."""
    mod = sys.modules.get(modname)
    path = getattr(mod, "__file__", None)
    if not path or not path.endswith(".py"):
        return set()
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError):
        return set()
    pkg = modname if Path(path).name == "__init__.py" else modname.rpartition(".")[0]
    out: set[str] = set()

    def walk(body):
        for n in body:
            if isinstance(n, ast.ImportFrom):
                base = pkg
                for _ in range(max(0, n.level - 1)):
                    base = base.rpartition(".")[0]
                src = (f"{base}.{n.module}" if n.module else base) if n.level else (n.module or "")
                if not src.startswith(PKG):
                    continue
                for a in n.names:
                    if f"{src}.{a.name}" not in sys.modules:      # a name, not a sub-module
                        out.add(src)
            elif isinstance(n, (ast.If, ast.Try)):
                for part in ("body", "orelse", "finalbody"):
                    walk(getattr(n, part, []) or [])
                for h in getattr(n, "handlers", []) or []:
                    walk(h.body)
    walk(tree.body)
    return out


def _plan(files: list[str]) -> tuple[list[str], list[str]]:
    """(modules to load again in order, changed modules that need a restart)."""
    changed = {_module_of(f) for f in files}
    restart = sorted(changed & NEEDS_RESTART)
    loaded = {n for n in sys.modules if n == PKG or n.startswith(PKG + ".")}
    want = (changed & loaded) - NEEDS_RESTART
    deps = {n: _copies_from(n) & loaded for n in loaded}
    grew = True
    while grew:                                   # everyone holding a copy from a module in the set
        grew = False
        for n, d in deps.items():
            if n not in want and n not in NEEDS_RESTART and d & want:
                want.add(n)
                grew = True
    order: list[str] = []
    seen: set[str] = set()

    def visit(n: str, trail: tuple = ()):
        if n in seen or n in trail:
            return
        for d in sorted(deps.get(n, ())):
            if d in want:
                visit(d, trail + (n,))
        seen.add(n)
        order.append(n)
    for n in sorted(want):
        visit(n)
    return order, restart


# ------------------------------------------------------------------ what a module remembers
def _remembered(modname: str, source: str) -> set[str]:
    tree = ast.parse(source)
    rebound = {name for n in ast.walk(tree) if isinstance(n, ast.Global) for name in n.names}
    keep_names: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name, val = n.targets[0].id, n.value
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
            name, val = n.target.id, n.value
        else:
            continue
        if name == "__keep__":
            try:
                keep_names |= set(ast.literal_eval(val))
            except (ValueError, SyntaxError):
                pass
            continue
        text = ast.unparse(val)
        made_by = ast.unparse(val.func).split(".")[-1] if isinstance(val, ast.Call) else ""
        if text in _EMPTY or made_by in _STATE_CALLS or name in rebound:
            keep_names.add(name)
    return keep_names


# ------------------------------------------------------------------ the load itself
def _classes_of(mods: set[str]) -> list[type]:
    """Every class written in one of these modules, and every class built on one of them. The engine copies
    (kaimera2, llamacpp_sycl2 ...) are made at run time and carry the module name "abc", not their own
    module's, so a class is also taken by what it is built on."""
    out = []
    for o in gc.get_objects():
        if not isinstance(o, type):
            continue
        try:
            if any(getattr(c, "__module__", None) in mods for c in type.mro(o)):
                out.append(o)
        except TypeError:
            pass
    return out


def _movable(obj) -> bool:
    if isinstance(obj, (BaseException, enum.Enum, type)):
        return False
    return not hasattr(type(obj), "__pydantic_validator__")


def _load_now(files: list[str]) -> dict:
    t0 = time.perf_counter()
    order, restart = _plan(files)
    report = {"ok": True, "files": [str(Path(f).relative_to(PKG_DIR.parent)) for f in files],
              "modules": order, "needs_restart": restart, "moved_objects": 0, "routes_rebuilt": False,
              "kept": {}}
    # 2. check first: nothing is touched when a changed file does not compile
    sources: dict[str, str] = {}
    for name in order:
        path = sys.modules[name].__file__
        try:
            sources[name] = Path(path).read_text()
            compile(sources[name], path, "exec")
        except (OSError, SyntaxError) as e:
            return {**report, "ok": False, "modules": [], "why": f"{Path(path).name} does not compile: {e}"}
    if not order:
        _SEEN.update(_dates())
        report["seconds"] = round(time.perf_counter() - t0, 3)
        return report

    modset = set(order)
    snapshots = {n: dict(sys.modules[n].__dict__) for n in order}
    old_classes = _classes_of(modset)
    old_ids = {id(c) for c in old_classes}
    moved: list[tuple[object, type]] = []
    app_before = None
    try:
        # 3. load each module again in place, carrying across what it remembers
        for name in order:
            mod = sys.modules[name]
            names = _remembered(name, sources[name])
            held = {k: mod.__dict__[k] for k in names if k in mod.__dict__}
            importlib.reload(mod)
            mod.__dict__.update(held)
            if held:
                report["kept"][name] = sorted(held)
        # 4. live objects onto the new classes
        fresh = {}
        for c in _classes_of(modset):
            if id(c) not in old_ids:
                fresh[(c.__module__, c.__qualname__)] = c
        swap = {}
        for c in old_classes:
            new = fresh.get((c.__module__, c.__qualname__))
            if new is not None and new is not c:
                swap[c] = new
        if swap:
            for obj in gc.get_objects():
                new = swap.get(type(obj))
                if new is None or not _movable(obj):
                    continue
                old = type(obj)
                try:
                    object.__setattr__(obj, "__class__", new)
                    moved.append((obj, old))
                except TypeError:
                    pass                           # a layout that cannot be moved keeps its old class
        report["moved_objects"] = len(moved)
        # 5. the routes
        if _APP_MODULE in modset and _LIVE_APP is not None:
            live = _LIVE_APP
            new_app = sys.modules[_APP_MODULE].create_app()
            app_before = (list(live.router.routes), list(live.user_middleware), dict(live.exception_handlers),
                          list(getattr(live.router, "on_startup", [])), list(getattr(live.router, "on_shutdown", [])),
                          live.middleware_stack)
            live.router.routes[:] = new_app.router.routes
            live.user_middleware[:] = new_app.user_middleware
            live.exception_handlers.clear()
            live.exception_handlers.update(new_app.exception_handlers)
            for attr in ("on_startup", "on_shutdown"):
                if hasattr(live.router, attr):
                    getattr(live.router, attr)[:] = getattr(new_app.router, attr, [])
            live.openapi_schema = None
            live.middleware_stack = None           # built again from the new parts at the next request
            report["routes_rebuilt"] = True
            report["routes"] = len(live.router.routes)
    except Exception as e:                          # 6. undo: every module, object and route as it was
        for obj, old in moved:
            try:
                object.__setattr__(obj, "__class__", old)
            except TypeError:
                pass
        for name, snap in snapshots.items():
            d = sys.modules[name].__dict__
            d.clear()
            d.update(snap)
        if app_before is not None:
            live = _LIVE_APP
            live.router.routes[:] = app_before[0]
            live.user_middleware[:] = app_before[1]
            live.exception_handlers.clear()
            live.exception_handlers.update(app_before[2])
            for attr, val in (("on_startup", app_before[3]), ("on_shutdown", app_before[4])):
                if hasattr(live.router, attr):
                    getattr(live.router, attr)[:] = val
            live.middleware_stack = app_before[5]
        log.exception("code load failed and was undone")
        return {**report, "ok": False, "modules": [], "moved_objects": 0, "routes_rebuilt": False,
                "why": f"{type(e).__name__}: {e}", "undone": True,
                "seconds": round(time.perf_counter() - t0, 3)}
    _SEEN.update(_dates())
    report["seconds"] = round(time.perf_counter() - t0, 3)
    return report


def _busy() -> str | None:
    if _INFLIGHT > 0:
        return f"{_INFLIGHT} request{'s' if _INFLIGHT != 1 else ''} being answered"
    for name, check in list(_BUSY.items()):
        try:
            why = check()
        except Exception:
            why = None
        if why:
            return str(why)
    return None


async def load(wait: float = 600.0) -> dict:
    """Load every changed file into the running server at the next quiet moment (waits up to `wait` seconds)."""
    global _LOADING
    if _LOADING:
        return {"ok": False, "why": "a load is already waiting for a quiet moment"}
    files = _changed_files()
    if not files:
        return {"ok": True, "files": [], "modules": [], "nothing_to_load": True}
    _LOADING = True
    t0 = time.monotonic()
    try:
        while True:
            why = _busy()
            if not why:
                break
            if time.monotonic() - t0 > wait:
                return {"ok": False, "waited_seconds": round(time.monotonic() - t0), "files_waiting": len(files),
                        "why": f"never quiet in {round(wait)} seconds: {why}. Nothing was loaded"}
            await asyncio.sleep(0.05)
        # from here to the end of _load_now there is no pause: no request can start in between
        report = _load_now(_changed_files())
        report["waited_seconds"] = round(time.monotonic() - t0, 1)
        report["when"] = time.time()
        _HISTORY.append(report)
        del _HISTORY[:-20]
        if report["ok"]:
            log.info("code loaded without a restart: %s (%s objects moved, routes rebuilt: %s, %.2f s)",
                     ", ".join(report["modules"]) or "nothing loaded", report["moved_objects"],
                     report["routes_rebuilt"], report["seconds"])
        else:
            log.error("code NOT loaded: %s", report.get("why"))
        return report
    finally:
        _LOADING = False


def status() -> dict:
    files = _changed_files()
    order, restart = _plan(files) if files else ([], [])
    return {"started": _STARTED, "changed_files": [str(Path(f).relative_to(PKG_DIR.parent)) for f in files],
            "would_load": order, "needs_restart": restart, "busy": _busy(), "loading": _LOADING,
            "history": _HISTORY[-5:]}
