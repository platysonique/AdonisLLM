"""
Server-side tools that let a model act on this box instead of guessing.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

Why server-side: a client cannot run these. Loading a model or asking SD.Next
for its status happens HERE, so the server executes them and feeds the result
back before the model answers. Any client -- the web UI, LMV, curl -- gets the
capability for free.

Kept deliberately small. A model that cannot reliably chain calls will not
navigate a big toolbox, and every schema costs context on every turn.
"""
from __future__ import annotations

import asyncio
import json
import os

import httpx

from . import sd_lore

SDNEXT = os.environ.get("SDNEXT_URL", "http://127.0.0.1:7860")
SELF = os.environ.get("ADONISLLM_SELF_URL", "http://127.0.0.1:11500")
TIMEOUT = 30.0

TOOL_NAMES = (
    # AdonisLLM's own model slot
    "current_model", "list_models", "load_model", "unload_model",
    # SD.Next: look, switch, generate, stop
    # drive the SCREEN, so the operator sees it happen
    # the whole surface, reachable without 260 schemas
    # filesystem, scoped and non-destructive
    "fs_list", "fs_mkdir", "fs_move", "fs_read_text", "fs_write_text",
    # know what a model IS, and why something failed
    # remember what was learned, and what worked
    "note_add", "note_get", "note_search",
    "recipe_save", "recipe_search", "lore_stats",
    # rzstudio: our own interface, driven by values rather than clicks
    # the entire SD.Next API, discovered rather than hand-listed
    # the tool set itself, discovered rather than all carried at once
    "tools_search",
)


async def _get(url: str, timeout: float = TIMEOUT):
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.get(url)
        r.raise_for_status()
        return r.json()


async def _post(url: str, body: dict, timeout: float = TIMEOUT):
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.post(url, json=body)
        r.raise_for_status()
        return r.json() if r.content else {}


# ------------------------------------------------------- AdonisLLM about itself

async def current_model() -> dict:
    """What is loaded, separated by KIND -- two different things report here.

    /v1/models lists the language model alongside a passthrough entry whose id is
    literally "SDNEXT". Handed back as one flat unlabelled list, a model asked
    "what is loaded?" reads "SDNEXT" as the name of an image model and answers
    with it. It is not a name, it is the bridge. So resolve it to the checkpoint
    SD.Next actually has resident, and label both, leaving nothing to guess.
    """
    d = await _get(f"{SELF}/v1/models")
    loaded = [m["id"] for m in d.get("data", []) if m.get("state") == "loaded"]
    llm = [m for m in loaded if m.upper() != "SDNEXT"]
    out: dict = {"language_model": llm[0] if llm else None}
    if len(llm) > 1:
        out["other_language_models"] = llm[1:]
    if any(m.upper() == "SDNEXT" for m in loaded):
        try:
            o = await _get(f"{SDNEXT}/sdapi/v1/options", timeout=20)
            out["image_model"] = o.get("sd_model_checkpoint")
            out["image_backend"] = "SD.Next"
        except Exception as e:
            out["image_model"] = None
            out["image_model_note"] = f"SD.Next is connected but did not answer: {type(e).__name__}"
    if not out.get("language_model") and not out.get("image_model"):
        out["note"] = "nothing is loaded"
    return out


async def list_models() -> dict:
    d = await _get(f"{SELF}/v1/models")
    out = []
    for m in d.get("data", [])[:60]:
        out.append({"id": m["id"], "state": m.get("state"),
                    "fits_vram": m.get("fits_vram")})
    return {"models": out}


async def _loaded_now() -> dict:
    """What AdonisLLM ACTUALLY has resident, read from the server."""
    try:
        return (await _get(f"{SELF}/admin/server", timeout=20)).get("loaded") or {}
    except Exception:
        return {}


async def load_model(model_id: str) -> dict:
    """Load a model, then confirm it is resident before saying so."""
    try:
        await _post(f"{SELF}/admin/models/load", {"model_id": model_id}, timeout=900)
    except httpx.HTTPStatusError as e:
        # The VRAM guard's refusal is the useful part -- pass it through verbatim
        # rather than reporting a bare failure.
        return {"ok": False, "error": e.response.text[:300],
                "loaded_now": await _loaded_now()}
    loaded = await _loaded_now()
    hit = any(model_id in v or model_id == k for k, v in loaded.items())
    return {"ok": hit, "verified": hit, "loaded_now": loaded,
            **({} if hit else {"error": "load returned success but the model is "
                                        "not resident — see sdnext_logs/server log"})}


async def unload_model(model_id: str) -> dict:
    """Unload, then confirm the VRAM is actually released.

    Verifying matters most here: loading a second model on top of one that
    never unloaded is how you hit an out-of-memory failure that looks like a
    bad model instead of a bad sequence.
    """
    try:
        r = await _post(f"{SELF}/admin/models/unload", {"model_id": model_id}, timeout=120)
    except httpx.HTTPStatusError as e:
        return {"ok": False, "error": e.response.text[:300]}
    still = await _loaded_now()
    gone = not any(model_id in v or model_id == k for k, v in still.items())
    return {"ok": gone, "verified": gone, "detail": r, "loaded_now": still,
            **({} if gone else {"error": "unload reported success but the model "
                                         "is still resident — do NOT load "
                                         "another model yet"})}


# ------------------------------------------------------------------- SD.Next

# ----------------------------------------------------------------- filesystem
#
# Rails, deliberately:
#   * every path must resolve INSIDE an allowed root (symlinks resolved first,
#     so ../.. and symlink escapes both fail)
#   * there is no delete tool at all -- unwanted things move to _trash/
#   * move and write never clobber an existing file
# The model driving this may be a 2-bit quant. Capability is fine; silent
# destruction is not, and the operator's standing rule is that data does not
# get deleted.
import shutil
import time
from pathlib import Path

def _read_roots() -> list[Path]:
    """Where reading is allowed. Wide on purpose: diagnosing a broken box means
    looking at configs, unit files and logs."""
    raw = os.environ.get("ADONISLLM_FS_READ_ROOTS", "")
    if raw:
        return [Path(x).expanduser().resolve() for x in raw.split(":") if x.strip()]
    cands = [Path.home(), Path("/etc"), Path("/var/log"), Path("/usr/share"),
             Path("/usr/lib/systemd"), Path("/proc")]
    return [p for p in cands if p.exists()]


def _write_roots() -> list[Path]:
    """Where creating/moving/overwriting is allowed. The home tree only --
    the model can look at /etc to tell you what is wrong, but it does not get
    to edit system files."""
    raw = os.environ.get("ADONISLLM_FS_WRITE_ROOTS", "")
    if raw:
        return [Path(x).expanduser().resolve() for x in raw.split(":") if x.strip()]
    return [Path.home()]


# Credentials stay out of the model's context by default. Anything read here
# could end up in a prompt, a log, or a saved conversation. Override with
# ADONISLLM_FS_ALLOW_SECRETS=1 if you deliberately want help with one.
_SECRET_HINTS = (".ssh", ".gnupg", ".aws", ".kube", "keyring", "secrets.json",
                 ".env", "id_rsa", ".pem", ".key", "credentials", "token")

# Optional deny-list for the fs tools. Empty by default -- the operator asked for
# full access to his own library and handles filtering himself. Set
# ADONISLLM_FS_BLOCK=/path:/path to fence off a tree.
def _blocked_trees() -> list[Path]:
    raw = os.environ.get("ADONISLLM_FS_BLOCK", "")
    if raw:
        return [Path(x).expanduser().resolve() for x in raw.split(":") if x.strip()]
    return []          # operator asked for full access; he filters his own library


def _is_blocked(p: Path) -> bool:
    for b in _blocked_trees():
        try:
            p.relative_to(b)
            return True
        except ValueError:
            continue
    return False


def _is_secret(p: Path) -> bool:
    if os.environ.get("ADONISLLM_FS_ALLOW_SECRETS") == "1":
        return False
    low = str(p).lower()
    return any(h in low for h in _SECRET_HINTS)


def _safe_path(path: str, write: bool = False) -> tuple[Path | None, str]:
    try:
        p = Path(path).expanduser()
        p = (p if p.is_absolute() else Path.home() / p)
        rp = p.resolve()
    except Exception as e:
        return None, f"bad path: {e}"[:120]
    if _is_secret(rp):
        return None, ("looks like a credential path; refusing so secrets do not "
                      "enter the model's context (set ADONISLLM_FS_ALLOW_SECRETS=1 "
                      "to override)")
    if _is_blocked(rp):
        return None, ("the generated-image library is off limits - the operator "
                      "reviews it himself. Do not list or read it.")
    roots = _write_roots() if write else _read_roots()
    for root in roots:
        try:
            rp.relative_to(root)
            return rp, ""
        except ValueError:
            continue
    kind = "writable" if write else "readable"
    return None, f"outside the {kind} roots: " + ", ".join(str(r) for r in roots)


def fs_list(path: str = "") -> dict:
    if not path:
        return {"readable": [str(r) for r in _read_roots()],
                "writable": [str(r) for r in _write_roots()],
                "note": "reading is wide so problems can be diagnosed; writing "
                        "is home-only, nothing is ever deleted, and overwrites "
                        "make a .bak first"}
    p, err = _safe_path(path)
    if err:
        return {"error": err}
    if not p.exists():
        return {"error": f"does not exist: {p}"}
    if p.is_file():
        return {"file": str(p), "bytes": p.stat().st_size}
    items = []
    for c in sorted(p.iterdir())[:200]:
        items.append({"name": c.name, "dir": c.is_dir(),
                      "bytes": (c.stat().st_size if c.is_file() else None)})
    return {"dir": str(p), "count": len(items), "items": items}


def fs_mkdir(path: str) -> dict:
    p, err = _safe_path(path, write=True)
    if err:
        return {"error": err}
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:180]}
    return {"ok": True, "created": str(p)}


def fs_move(src: str, dst: str) -> dict:
    """Move or rename. Never overwrites; to discard something, move it to
    a folder named _trash and let the operator empty it."""
    sp, e1 = _safe_path(src, write=True)
    dp, e2 = _safe_path(dst, write=True)
    if e1:
        return {"error": f"source {e1}"}
    if e2:
        return {"error": f"destination {e2}"}
    if not sp.exists():
        return {"error": f"source does not exist: {sp}"}
    if dp.is_dir():
        dp = dp / sp.name
    if dp.exists():
        return {"error": f"refusing to overwrite existing {dp}"}
    try:
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(sp), str(dp))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:180]}
    return {"ok": True, "moved": str(sp), "to": str(dp)}


def fs_read_text(path: str, max_chars: int = 4000) -> dict:
    p, err = _safe_path(path)
    if err:
        return {"error": err}
    if not p.is_file():
        return {"error": f"not a file: {p}"}
    try:
        txt = p.read_text(errors="replace")
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:180]}
    n = max(200, min(int(max_chars), 20000))
    return {"path": str(p), "truncated": len(txt) > n, "content": txt[:n]}


def fs_write_text(path: str, content: str, overwrite: bool = False) -> dict:
    p, err = _safe_path(path, write=True)
    if err:
        return {"error": err}
    backup = None
    if p.exists():
        if not overwrite:
            return {"error": f"{p} exists; pass overwrite=true to replace it "
                             "(the original is backed up automatically)"}
        # Repair means replacing files, so allow it -- but never without a copy.
        backup = p.with_name(p.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S"))
        try:
            shutil.copy2(p, backup)
        except Exception as e:
            return {"error": f"could not back up before overwrite: {e}"[:180]}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:180]}
    out = {"ok": True, "wrote": str(p), "chars": len(content)}
    if backup:
        out["backup"] = str(backup)
    return out


def _outputs_root() -> Path:
    return Path(os.environ.get("SDNEXT_OUTPUTS",
                Path.home() / "sdnext0" / "sdnext" / "outputs"))


def _newest_output(since: float) -> str | None:
    """Newest image SD.Next wrote after `since`. The API returns no path, so the
    outputs tree is the only place to learn where the file actually went."""
    root = Path(os.environ.get("SDNEXT_OUTPUTS",
                Path.home() / "sdnext0" / "sdnext" / "outputs"))
    if not root.is_dir():
        return None
    best, best_t = None, since
    for ext in ("*.jpg", "*.png", "*.webp"):
        for f in root.rglob(ext):
            try:
                t = f.stat().st_mtime
            except OSError:
                continue
            if t > best_t:
                best, best_t = f, t
    if not best:
        return None
    try:
        return str(best.relative_to(root.parent))
    except ValueError:
        return str(best)


_SPEC: dict = {}


async def _spec() -> dict:
    """Fetch and cache SD.Next's OpenAPI spec (260 paths, extensions included)."""
    global _SPEC
    if not _SPEC:
        _SPEC = await _get(f"{SDNEXT}/openapi.json", timeout=60)
    return _SPEC


# ------------------------------------------------- model metadata & diagnosis

def _read_safetensors_header(path: Path, cap: int = 8 * 1024 * 1024) -> dict:
    """Read a .safetensors header without loading the weights.

    Layout: 8 bytes little-endian header length, then that many bytes of JSON.
    So a 7 GB checkpoint costs a couple of reads, not 7 GB of I/O. The cap
    stops a corrupt length field from trying to allocate the whole file.
    """
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return {"error": "file too short to be safetensors"}
        n = int.from_bytes(raw, "little")
        if n <= 0 or n > cap:
            return {"error": f"implausible header length {n} — not safetensors?"}
        try:
            return json.loads(f.read(n).decode("utf-8", "replace"))
        except ValueError as e:
            return {"error": f"header is not valid JSON: {e}"}


# ------------------------------------------------------- notes, scores, recipes

async def note_add(subject: str, note: str = "", topic: str = "",
                   score: float | None = None, tags: str = "",
                   kind: str = "unknown") -> dict:
    """Write down what you learned about a model, and optionally score it.

    This is the memory that makes the next choice better: "this checkpoint is
    bad at houses" is worth nothing if it dies with the conversation. Scores
    are 0-10 against a TOPIC ('houses', 'faces', 'hands') and average over
    repeat observations, so one bad generation does not condemn a model.
    """
    return sd_lore.add_note(subject, note, kind=kind, topic=topic or None,
                            score=score,
                            tags=[t for t in (tags or "").split(",") if t.strip()])


async def note_get(subject: str, limit: int = 20) -> dict:
    """Everything recorded about one model: notes and per-topic scores."""
    return sd_lore.get(subject, limit=limit)


async def note_search(query: str = "", topic: str = "",
                      min_score: float | None = None, limit: int = 20) -> dict:
    """Find models by what was learned about them.

    'Which checkpoint is good for houses?' -> topic='houses', min_score=7.
    Answers from recorded experience instead of from a guess.
    """
    return sd_lore.search(query=query, topic=topic, min_score=min_score, limit=limit)


async def recipe_save(name: str, params: dict, rating: float | None = None,
                      notes: str = "", tags: str = "") -> dict:
    """Record the exact parameters behind a generation that worked.

    Pass the real settings used -- prompt, negative, checkpoint, LoRAs, steps,
    cfg, sampler, seed, size. That is what makes it reproducible later instead
    of half-remembered.
    """
    return sd_lore.save_recipe(name, params, rating=rating, notes=notes,
                               tags=[t for t in (tags or "").split(",") if t.strip()])


async def recipe_search(query: str = "", tag: str = "",
                        min_rating: float | None = None, limit: int = 10) -> dict:
    """Find a saved set of parameters to reuse."""
    return sd_lore.search_recipes(query=query, tag=tag, min_rating=min_rating,
                                  limit=limit)


async def lore_stats() -> dict:
    """How much has actually been learned so far."""
    return sd_lore.stats()


# ------------------------------------------------------------------ rzstudio
# Our own front end (:7998). Parameters are discovered from SD.Next's API and
# held as plain JSON state, so these tools set VALUES -- there is no DOM to
# click, no tab to be on the wrong one of, and no widget that can look set
# without being set. Everything is validated against the discovered catalogue
# and read back, so a rejected parameter is reported by name.

STUDIO = os.environ.get("RZSTUDIO_URL", "http://127.0.0.1:7998")


async def tools_search(query: str = "", limit: int = 12) -> dict:
    """Find host tools by name or purpose and return their full schemas.

    Same idea as sdnext_api_search: carrying every schema on every turn is
    what makes a turn slow, so the set is REFERENCED and pulled in when it is
    actually wanted. A tool found here can be called immediately -- the server
    dispatches by name, so it does not matter that its schema was not attached
    up front.
    """
    q = (query or "").strip().lower()
    hits = []
    for t in TOOLS:
        f = t.get("function") or {}
        name = f.get("name") or ""
        if name in CORE_TOOL_NAMES:
            continue                      # already attached; do not re-serve it
        hay = (name + " " + (f.get("description") or "")).lower()
        if not q or all(w in hay for w in q.split()):
            hits.append(t)
        if len(hits) >= max(1, int(limit)):
            break
    return {"query": query, "found": len(hits), "tools": hits,
            "note": "Call any of these by name now; no further setup needed."}



# --------------------------------------------- SD.Next, through the SCREEN not the API
# The API changes the server's state; the page the operator is looking at holds its own
# copy and never hears about it. Writing settings through the API therefore looks like
# nothing happened: an empty prompt box, no progress, and an image that arrives in a
# folder instead of in front of them. These two go through the rz-uibridge extension
# instead, which applies the change to the live control and reports back the value the
# control actually holds afterwards.

EXECUTORS = {
    "current_model": current_model,
    "list_models": list_models,
    "load_model": load_model,
    "unload_model": unload_model,
    "tools_search": tools_search,
    "fs_list": fs_list,
    "fs_mkdir": fs_mkdir,
    "fs_move": fs_move,
    "fs_read_text": fs_read_text,
    "fs_write_text": fs_write_text,
    "note_add": note_add,
    "note_get": note_get,
    "note_search": note_search,
    "recipe_save": recipe_save,
    "recipe_search": recipe_search,
    "lore_stats": lore_stats,
}

_S = {"type": "string"}
_I = {"type": "integer"}


def _t(name, desc, props, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required or []}}}


TOOLS = [
    _t("current_model", "Report what is loaded right now: language_model is the "
       "LLM answering, image_model is the SD.Next checkpoint. Call this instead "
       "of guessing when asked what model is running.", {}),
    _t("list_models", "List models available to AdonisLLM and whether each is "
       "loaded and fits in VRAM.", {}),
    _t("load_model", "Load a model into AdonisLLM. Only one engine slot exists, "
       "so this may evict what is currently loaded.",
       {"model_id": {**_S, "description": "exact id from list_models"}},
       ["model_id"]),
    _t("unload_model", "Unload a model from AdonisLLM to free VRAM.",
       {"model_id": {**_S, "description": "exact id from list_models"}},
       ["model_id"]),
    _t("fs_list", "List a directory, or call with no path to see which "
       "locations are readable and writable.",
       {"path": {**_S, "description": "absolute path, or empty to show roots"}}),
    _t("fs_mkdir", "Create a folder (parents included). Home tree only.",
       {"path": _S}, ["path"]),
    _t("fs_move", "Move or rename a file or folder. Never overwrites. To "
       "discard something, move it into a folder named _trash - there is no "
       "delete tool.",
       {"src": _S, "dst": _S}, ["src", "dst"]),
    _t("fs_read_text", "Read a text file - config, log, script - to inspect or "
       "diagnose it. Reading is allowed system-wide (/etc, /var/log included).",
       {"path": _S, "max_chars": _I}, ["path"]),
    _t("fs_write_text",
       "Write a text file in the home tree. Refuses to replace an existing file "
       "unless overwrite=true, and always copies the original to a .bak first.",
       {"path": _S, "content": _S,
        "overwrite": {"type": "boolean", "description": "replace an existing file (backed up)"}},
       ["path", "content"]),

    # --- learning: notes, scores, recipes ------------------------------------
    _t("note_add",
       "Record what you learned about a model, and optionally score it. Use "
       "this whenever a model turns out good or bad at something ('weak at "
       "houses', 'excellent hands') so the next choice is informed instead of "
       "guessed. Scores are 0-10 against a TOPIC and average over repeats, so "
       "one bad generation does not condemn a model.",
       {"subject": {**_S, "description": "checkpoint or LoRA name"},
        "note": {**_S, "description": "what you observed, in plain words"},
        "topic": {**_S, "description": "what the score is about, e.g. 'houses', 'faces'"},
        "score": {"type": "number", "description": "0-10 for this topic; needs a topic"},
        "tags": {**_S, "description": "optional comma-separated tags"},
        "kind": {**_S, "description": "checkpoint | lora | style"}},
       ["subject"]),
    _t("note_get", "Everything recorded about one model: notes and per-topic "
       "scores. Call before recommending a model, to use what is already known.",
       {"subject": {**_S, "description": "checkpoint or LoRA name"},
        "limit": {**_I, "description": "how many notes, default 20"}},
       ["subject"]),
    _t("note_search",
       "Find models by what was learned about them. 'Which checkpoint is good "
       "for houses?' -> topic='houses', min_score=7. Answers from recorded "
       "experience rather than from a guess.",
       {"query": {**_S, "description": "text to look for in notes"},
        "topic": {**_S, "description": "scored topic, e.g. 'houses'"},
        "min_score": {"type": "number", "description": "only at or above this score"},
        "limit": {**_I, "description": "default 20"}}),
    _t("recipe_save",
       "Write down the exact parameters behind a generation that worked, so it "
       "can be reproduced and reused. Pass the REAL settings used: prompt, "
       "negative, checkpoint, LoRAs, steps, cfg, sampler, seed, size.",
       {"name": {**_S, "description": "short name for this recipe"},
        "params": {"type": "object", "description": "the actual generation settings"},
        "rating": {"type": "number", "description": "0-10, how good the result was"},
        "notes": {**_S, "description": "why it worked / what it is for"},
        "tags": {**_S, "description": "optional comma-separated tags"}},
       ["name", "params"]),
    _t("recipe_search", "Find a saved set of generation parameters to reuse.",
       {"query": {**_S, "description": "text to match"},
        "tag": {**_S, "description": "exact tag"},
        "min_rating": {"type": "number", "description": "only at or above this rating"},
        "limit": {**_I, "description": "default 10"}}),
    _t("lore_stats", "How much has actually been learned so far: how many "
       "models have notes, which topics are scored, how many recipes exist.", {}),

    # --- rzstudio: our own interface, driven by values not clicks ------------
]


async def run(name: str, args: dict) -> dict:
    fn = EXECUTORS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        return await fn(**args)
    except TypeError as e:
        return {"error": "bad arguments", "detail": str(e)[:200]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:250]}


# --- lazy tool loading -------------------------------------------------------
# TOOLS stays exactly as it is: all of it, always available, dispatched by name.
# What changes is how many schemas ride along on a turn that did not ask for
# them. CORE is what a normal turn actually reaches for, plus the two discovery
# gateways and tools_search; everything else is one call away.
TOOLS.append(_t(
    "tools_search",
    "Find more tools by name or purpose and get their schemas. Only a core set "
    "is attached up front -- if you need to do something you have no tool for "
    "(loras, styles, video, notes, recipes, files, logs, diagnostics, images), "
    "search here first, then call what you find by name.",
    {"query": {"type": "string",
               "description": "What you want to do, e.g. 'lora', 'video', 'logs'."},
     "limit": {"type": "integer", "description": "Max tools to return (default 12)."}}))

# The split is NOT by how often a tool is used. It is by what happens when the
# tool is absent. Measured on Luna-Q8: asked to list the loras with these behind
# tools_search, the model did not go looking -- it INVENTED "cyberpunk_v2" with
# fabricated trigger words, while the box actually holds 148 real ones. With the
# tool present it returned the real list, exactly. So every tool that answers
# "what is actually on this machine" is carried always; a missing fact gets
# confabulated, and a confident lie about his own setup is worse than any
# latency. Only tools that DO something rare -- video, files, notes, recipes --
# sit behind tools_search, where the model asking for them is deliberate.
CORE_TOOL_NAMES = (
    # driving the operator's SCREEN is the normal path, not a fallback, so these ride
    # along rather than waiting to be discovered -- a model that has to search for them
    # first will reach for the invisible API instead
    # what is loaded / what exists -- never let these be guessed
    "current_model", "list_models",
    # driving the studio -- these ARE the interface. studio_mode/module are how
    # a module appears "out of thin air" for inpaint; behind tools_search the
    # model never reaches them and the feature silently does not exist.
    # gateways to the whole surface without carrying it
    "tools_search",
)

CORE_TOOLS = [t for t in TOOLS
              if ((t.get("function") or {}).get("name")) in CORE_TOOL_NAMES]
