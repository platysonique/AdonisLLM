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
    "sdnext_status", "sdnext_list_checkpoints", "sdnext_switch_checkpoint",
    "sdnext_list_loras", "sdnext_lora_info", "sdnext_list_styles",
    "sdnext_generate_image", "sdnext_list_video_models", "sdnext_generate_video",
    "sdnext_interrupt",
    # the whole surface, reachable without 260 schemas
    "sdnext_api_search", "sdnext_api_call",
    "sdnext_list_images", "sdnext_image_info",
    # filesystem, scoped and non-destructive
    "fs_list", "fs_mkdir", "fs_move", "fs_read_text", "fs_write_text",
    # know what a model IS, and why something failed
    "sdnext_checkpoint_info", "sdnext_logs", "sdnext_diagnose",
    # remember what was learned, and what worked
    "note_add", "note_get", "note_search",
    "recipe_save", "recipe_search", "lore_stats",
    # rzstudio: our own interface, driven by values rather than clicks
    "studio_sections", "studio_read", "studio_set", "studio_mode",
    "studio_module", "studio_generate",
    "studio_loras", "studio_progress", "studio_interrupt",
    # the entire SD.Next API, discovered rather than hand-listed
    "studio_ops", "studio_op", "studio_call",
    "studio_preflight", "studio_preflight_fix",
    "studio_save_dir", "studio_goto_param",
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
    d = await _get(f"{SELF}/v1/models")
    loaded = [m["id"] for m in d.get("data", []) if m.get("state") == "loaded"]
    return {"loaded": loaded or None,
            "note": "nothing is loaded" if not loaded else None}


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

async def sdnext_status() -> dict:
    """What SD.Next is doing AND what it currently has loaded.

    The loaded checkpoint belongs here: "which model am I on?" is the most
    common thing to need, and without it the assistant either guesses or has to
    be told. Progress alone never answered that.
    """
    try:
        p = await _get(f"{SDNEXT}/sdapi/v1/progress", timeout=15)
    except Exception as e:
        return {"reachable": False, "error": f"{type(e).__name__}: {e}"[:200]}
    s = p.get("state", {}) or {}
    out = {"reachable": True, "busy": bool(s.get("job")),
           "job": s.get("job") or "idle",
           "progress": round(p.get("progress", 0) or 0, 3)}
    try:
        o = await _get(f"{SDNEXT}/sdapi/v1/options", timeout=20)
        out["loaded_checkpoint"] = o.get("sd_model_checkpoint")
        for key, name in (("sd_model_refiner", "loaded_refiner"),
                          ("sd_vae", "vae"),
                          ("sd_backend", "backend")):
            v = o.get(key)
            if v not in (None, "", "None", "none"):
                out[name] = v
    except Exception as e:
        out["loaded_checkpoint"] = None
        out["checkpoint_error"] = f"could not read options: {type(e).__name__}"
    return out


async def sdnext_generate_image(prompt: str, negative_prompt: str = "",
                                width: int = 1024, height: int = 1024,
                                steps: int = 20, seed: int = -1) -> dict:
    body = {"prompt": prompt, "negative_prompt": negative_prompt,
            "width": int(width), "height": int(height), "steps": int(steps),
            "seed": int(seed), "save_images": True, "send_images": False}
    since = time.time() - 2          # anything written from here on is ours
    try:
        r = await _post(f"{SDNEXT}/sdapi/v1/txt2img", body, timeout=1800)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:250]}
    info = {}
    try:
        info = json.loads(r.get("info") or "{}")
    except Exception:
        pass
    # Never return pixels: one 1024x1024 PNG is ~2MB of base64 and would blow
    # the context in a single tool result. Return WHERE it landed instead, plus a
    # URL the browser can render, so the user does not have to go open a folder
    # to find out what was made.
    newest = _newest_output(since)
    if newest:
        return {"ok": True, "seed": info.get("seed"), "saved_to": newest,
                "view_url": f"{SDNEXT}/file={newest}",
                "note": "tell the user the view_url so the image can be shown"}

    # NO IMAGE WAS PRODUCED. This used to return ok:True and claim it had been
    # "saved to the outputs folder" -- a lie built into the tool, and the reason
    # a failed generation was reported as a success. A request that returns 200
    # while producing nothing is a FAILURE, and the cause is always in SD.Next's
    # log, so fetch it here rather than making the caller think to ask.
    diag = await sdnext_diagnose()
    errs = diag.get("recent") or []
    return {
        "ok": False,
        "error": "SD.Next accepted the request but produced NO image.",
        "images_produced": 0,
        "sdnext_errors": errs[-12:],
        "note": ("Tell the user plainly that the generation FAILED and give the "
                 "cause from sdnext_errors in your own words. Do NOT say an "
                 "image was created, saved, or is on its way. If sdnext_errors "
                 "is empty, call sdnext_logs with no filter and read the tail."),
    }


async def sdnext_list_checkpoints() -> dict:
    """The SDXL/SD checkpoints SD.Next can switch between."""
    try:
        r = await _get(f"{SDNEXT}/sdapi/v1/sd-models")
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    return {"checkpoints": [m.get("title") or m.get("model_name") for m in r][:60]}


async def sdnext_switch_checkpoint(title: str) -> dict:
    """Change the loaded image checkpoint, then PROVE it changed.

    The POST returning 200 only means SD.Next accepted the request. It can and
    does keep the previous checkpoint -- out of VRAM, corrupt file, bad name --
    while answering 200. Reporting ok:True on that basis is how a caller ends
    up generating with the wrong model and trusting the result, so this reads
    the live option back and reports what is ACTUALLY loaded.
    """
    try:
        before = (await _get(f"{SDNEXT}/sdapi/v1/options", timeout=30)
                  ).get("sd_model_checkpoint")
    except Exception:
        before = None
    try:
        await _post(f"{SDNEXT}/sdapi/v1/options",
                    {"sd_model_checkpoint": title}, timeout=900)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:250],
                "still_loaded": before}
    now = before
    for _ in range(30):                       # weights land asynchronously
        try:
            now = (await _get(f"{SDNEXT}/sdapi/v1/options", timeout=30)
                   ).get("sd_model_checkpoint")
        except Exception:
            now = None
        if now and (now == title or title.split(" [")[0] in now):
            return {"ok": True, "verified": True, "checkpoint": now,
                    "was": before}
        await asyncio.sleep(2)
    return {"ok": False, "verified": False, "requested": title,
            "still_loaded": now, "was": before,
            "error": "SD.Next accepted the switch but the loaded checkpoint did "
                     "not change. Check sdnext_logs for the reason before "
                     "generating anything."}


async def sdnext_list_loras(filter: str = "") -> dict:
    try:
        r = await _get(f"{SDNEXT}/sdapi/v1/loras", timeout=45)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    names = [x.get("name") for x in r if isinstance(x, dict) and x.get("name")]
    total = len(names)
    if filter:
        hits = [n for n in names if filter.lower() in n.lower()]
        if not hits:
            # NEVER answer a filtered miss with a bare count of 0. The filter is
            # a substring match on the FILENAME -- searching "anime" or "nsfw"
            # matches nothing here even with 148 installed, and a model reading
            # {"count": 0} concludes the user owns no loras and tells him so.
            # Say what actually happened and hand back the real names.
            return {"count": 0, "loras": [], "total_installed": total,
                    "filter": filter,
                    "note": (f"No lora FILENAME contains {filter!r}. This is a "
                             f"filename substring match, not a category search: "
                             f"{total} loras ARE installed. Do not say the user "
                             f"has none. Browse the sample below or call again "
                             f"with no filter."),
                    "sample": names[:50]}
        return {"count": len(hits), "loras": hits[:50], "total_installed": total,
                "filter": filter}
    return {"count": total, "loras": names[:50], "total_installed": total,
            "truncated": total > 50}


async def sdnext_lora_info(name: str) -> dict:
    """Read one LoRA's training metadata so the model can use it correctly.

    Distilled, not dumped: the raw ss_* blob is tens of KB per LoRA and would
    blow the context. What actually matters when writing a prompt is the
    architecture (an SD1.5 LoRA on an SDXL checkpoint just produces noise),
    the trigger words it was trained on, and dim/alpha, which informs weight.
    Coverage is uneven -- measured on this box: 90% carry architecture, 81% a
    base model, only 46% carry usable trigger tags -- so say what is missing
    rather than inventing it.
    """
    try:
        items = await _get(f"{SDNEXT}/sdapi/v1/loras", timeout=45)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    low = (name or "").lower()
    hit = None
    for it in items:
        if not isinstance(it, dict):
            continue
        if low in (it.get("name") or "").lower() or low in (it.get("alias") or "").lower():
            hit = it
            if (it.get("name") or "").lower() == low:
                break
    if hit is None:
        near = [i.get("name") for i in items
                if isinstance(i, dict) and low[:4] and low[:4] in (i.get("name") or "").lower()]
        return {"error": f"no LoRA matching {name!r}", "did_you_mean": near[:8]}

    md = hit.get("metadata") or {}
    tf = md.get("ss_tag_frequency")
    if isinstance(tf, str):
        try:
            tf = json.loads(tf)
        except Exception:
            tf = None
    tags: dict = {}
    for _, bucket in (tf or {}).items():
        if isinstance(bucket, dict):
            for t, c in bucket.items():
                tags[t] = tags.get(t, 0) + c
    triggers = [t for t, _ in sorted(tags.items(), key=lambda x: -x[1])[:12]]

    out = {
        "name": hit.get("name"),
        "alias": hit.get("alias"),
        "architecture": md.get("modelspec.architecture") or md.get("ss_base_model_version"),
        "trained_on": md.get("ss_sd_model_name"),
        "resolution": md.get("ss_resolution") or md.get("modelspec.resolution"),
        "network_dim": md.get("ss_network_dim"),
        "network_alpha": md.get("ss_network_alpha"),
        "trigger_words": triggers or None,
    }
    if not triggers:
        out["note"] = ("no trigger words recorded in this LoRA's metadata - do not "
                       "invent one; try the LoRA name itself or ask the user")
    return {k: v for k, v in out.items() if v is not None}


async def sdnext_list_styles(filter: str = "") -> dict:
    try:
        r = await _get(f"{SDNEXT}/sdapi/v1/prompt-styles", timeout=45)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    names = [x.get("name") for x in r if isinstance(x, dict) and x.get("name")]
    if filter:
        names = [n for n in names if filter.lower() in n.lower()]
    return {"count": len(names), "styles": names[:50]}


async def sdnext_list_video_models() -> dict:
    """Engine -> model names. Repo URLs are stripped: the pair is all that
    generate_video needs, and the URLs alone cost hundreds of tokens."""
    try:
        r = await _get(f"{SDNEXT}/sdapi/v1/video/models", timeout=45)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    eng: dict = {}
    if isinstance(r, list):
        for m in r:
            if isinstance(m, dict) and m.get("engine") and m.get("name"):
                eng.setdefault(m["engine"], []).append(m["name"])
    return {"engines": eng}


async def sdnext_generate_video(prompt: str, engine: str, model: str,
                                negative_prompt: str = "", width: int = 832,
                                height: int = 480, frames: int = 49,
                                steps: int = 20, seed: int = -1) -> dict:
    body = {"engine": engine, "model": model, "prompt": prompt,
            "negative_prompt": negative_prompt, "width": int(width),
            "height": int(height), "frames": int(frames), "steps": int(steps),
            "seed": int(seed)}
    try:
        r = await _post(f"{SDNEXT}/sdapi/v1/video", body, timeout=3600)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:250]}
    return {"ok": True, "result": str(r)[:300]}


async def sdnext_interrupt() -> dict:
    try:
        await _post(f"{SDNEXT}/sdapi/v1/interrupt", {}, timeout=15)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    return {"ok": True}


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


async def sdnext_list_images(limit: int = 12, contains: str = "",
                             folder: str = "") -> dict:
    """Most recent images from the library, newest first.

    Returns paths and view URLs, never pixels. `contains` filters on the
    filename, which carries the checkpoint name and date in SD.Next's naming.
    """
    root = _outputs_root()
    if not root.is_dir():
        return {"error": f"outputs folder not found: {root}"}
    base = (root / folder) if folder else root
    try:
        base = base.resolve()
        base.relative_to(root.resolve())
    except Exception:
        return {"error": "folder must be inside the outputs tree"}
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.mp4"):
        for f in base.rglob(ext):
            if contains and contains.lower() not in f.name.lower():
                continue
            try:
                files.append((f.stat().st_mtime, f))
            except OSError:
                continue
    files.sort(key=lambda x: -x[0])
    n = max(1, min(int(limit), 50))
    out = []
    for t, f in files[:n]:
        rel = str(f.relative_to(root.parent))
        out.append({"path": rel,
                    "view_url": f"{SDNEXT}/file={rel}",
                    "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(t))})
    return {"total_matched": len(files), "showing": len(out), "images": out}


async def sdnext_image_info(path: str) -> dict:
    """Generation parameters stored inside one image, when SD.Next wrote them.

    Coverage is uneven: PNGs usually carry a `parameters` text chunk, JPEGs
    often carry nothing. Say so rather than inventing a prompt.
    """
    root = _outputs_root()
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = root.parent / path
    try:
        p = p.resolve()
        p.relative_to(root.resolve())
    except Exception:
        return {"error": "path must be inside the outputs tree"}
    if not p.is_file():
        return {"error": f"no such image: {p}"}
    try:
        from PIL import Image
        with Image.open(p) as im:
            info = dict(im.info or {})
            size = im.size
            raw = info.get("parameters") or info.get("prompt") or ""
            if not raw:
                ex = im.getexif()
                for tag in (270, 37510):
                    v = ex.get(tag) if ex else None
                    if v:
                        raw = v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
                        break
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:180]}
    out = {"path": str(p.relative_to(root.parent)), "size": f"{size[0]}x{size[1]}",
           "view_url": f"{SDNEXT}/file={p.relative_to(root.parent)}"}
    if raw:
        out["parameters"] = str(raw)[:1500]
    else:
        out["note"] = "no generation parameters embedded in this file"
    return out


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


async def sdnext_api_search(query: str, limit: int = 15) -> dict:
    """Find endpoints across the WHOLE SD.Next API, extensions included.

    260 paths cannot be handed to a model as 260 tool schemas -- it drowns and
    starts inventing field names. So the surface stays discoverable instead:
    search it, then call what you found with sdnext_api_call.
    """
    try:
        spec = await _spec()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    q = (query or "").lower()
    hits = []
    for path, ops in (spec.get("paths") or {}).items():
        for method, op in (ops or {}).items():
            if not isinstance(op, dict):
                continue
            blob = f"{path} {op.get('summary','')} {op.get('operationId','')}".lower()
            if q and q not in blob:
                continue
            entry = {"method": method.upper(), "path": path}
            if op.get("summary"):
                entry["summary"] = op["summary"][:90]
            req = [pp.get("name") for pp in (op.get("parameters") or [])
                   if pp.get("required")]
            if req:
                entry["required_params"] = req
            if (op.get("requestBody") or {}):
                entry["takes_json_body"] = True
            hits.append(entry)
            if len(hits) >= max(1, min(int(limit), 40)):
                break
        if len(hits) >= max(1, min(int(limit), 40)):
            break
    return {"query": query, "matches": hits,
            "note": None if hits else "nothing matched - try a broader word"}


async def sdnext_api_call(method: str, path: str, body: dict | None = None,
                          timeout_s: int = 300) -> dict:
    """Call any SD.Next endpoint found via sdnext_api_search."""
    m = (method or "GET").upper()
    if not path.startswith("/"):
        path = "/" + path
    url = f"{SDNEXT}{path}"
    try:
        async with httpx.AsyncClient(timeout=float(timeout_s)) as c:
            r = await c.request(m, url, json=body if m != "GET" else None,
                                params=body if m == "GET" else None)
        text = r.text or ""
        try:
            data = r.json()
        except Exception:
            data = None
        # Results can be enormous (image lists, base64). Cap what re-enters context.
        payload = json.dumps(data) if data is not None else text
        truncated = len(payload) > 4000
        return {"status": r.status_code, "truncated": truncated,
                "result": payload[:4000]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:250]}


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


async def sdnext_checkpoint_info(title: str) -> dict:
    """Read what a checkpoint actually IS, from the file itself.

    Distilled, not dumped: a checkpoint header lists every tensor, which is
    hundreds of KB and useless in a prompt. What decides whether a model suits
    a job is its architecture (SDXL vs SD1.5 vs Flux -- they need different
    resolutions and CFG), what it was merged or trained from, and whatever the
    author wrote into __metadata__. Anything absent is reported as absent
    rather than guessed at.
    """
    try:
        models = await _get(f"{SDNEXT}/sdapi/v1/sd-models", timeout=60)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    low = (title or "").strip().lower()
    hit = None
    for m in models:
        if not isinstance(m, dict):
            continue
        for field in ("title", "model_name", "filename"):
            v = (m.get(field) or "").lower()
            if v and (low == v or low in v):
                hit = m
                break
        if hit and low == (hit.get("title") or "").lower():
            break
    if hit is None:
        near = [m.get("model_name") for m in models
                if isinstance(m, dict) and low[:4] and low[:4] in (m.get("model_name") or "").lower()]
        return {"error": f"no checkpoint matching {title!r}", "did_you_mean": near[:8]}

    fn = hit.get("filename") or ""
    out = {"title": hit.get("title"), "model_name": hit.get("model_name"),
           "hash": hit.get("hash") or hit.get("sha256"), "file": fn}
    pth = Path(fn)
    if not pth.is_file():
        out["note"] = "listed by SD.Next but not readable on disk from here"
        return out
    out["size_gb"] = round(pth.stat().st_size / 1e9, 2)
    if pth.suffix.lower() != ".safetensors":
        out["note"] = f"{pth.suffix} format — header metadata not readable"
        return out

    hdr = _read_safetensors_header(pth)
    if "error" in hdr:
        out["note"] = hdr["error"]
        return out
    meta = hdr.get("__metadata__") or {}
    keys = [k for k in hdr if k != "__metadata__"]

    # Architecture from the tensor names -- authors frequently leave metadata
    # blank, but the shape of the network never lies.
    joined = " ".join(keys[:4000])
    if "double_blocks" in joined or "single_blocks" in joined:
        arch = "Flux"
    elif "conditioner.embedders.1" in joined or "add_embedding" in joined:
        arch = "SDXL"
    elif "model.diffusion_model" in joined or "cond_stage_model" in joined:
        arch = "SD1.5 / SD2.x"
    else:
        arch = "unknown"
    out["architecture"] = arch
    out["tensor_count"] = len(keys)
    interesting = ("ss_base_model_version", "ss_sd_model_name", "modelspec.architecture",
                   "modelspec.title", "modelspec.description", "modelspec.author",
                   "modelspec.resolution", "ss_resolution", "ss_clip_skip",
                   "ss_num_train_images", "ss_tag_frequency", "ss_output_name")
    picked = {k: (str(v)[:400]) for k, v in meta.items() if k in interesting}
    extra = {k: str(v)[:200] for k, v in meta.items()
             if k not in interesting and not k.startswith("ss_")}
    out["metadata"] = picked or None
    out["other_metadata"] = dict(list(extra.items())[:12]) or None
    if not meta:
        out["metadata_note"] = ("this checkpoint carries NO author metadata — "
                                "architecture above is inferred from tensor names")
    return out


async def sdnext_logs(lines: int = 80, level: str = "", since: str = "") -> dict:
    """Read SD.Next's actual log output — this is how you answer 'why did that fail?'.

    SD.Next runs as the systemd user unit 'sdnext', so its terminal output is
    the journal. Failures that the HTTP API reports as a bare 500 (or as
    nothing at all) are spelled out here: OOM, a missing VAE, a bad LoRA, a
    checkpoint that would not load. Read this BEFORE speculating about a cause.
    """
    n = max(1, min(int(lines or 80), 400))
    cmd = ["journalctl", "--user", "-u", "sdnext", "-n", str(n),
           "--no-pager", "--output=cat"]
    if since:
        cmd += ["--since", str(since)[:40]]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
    except Exception as e:
        return {"error": f"could not read the journal: {type(e).__name__}: {e}"[:200]}
    text = (out or b"").decode("utf-8", "replace")
    rows = [ln for ln in text.splitlines() if ln.strip()]
    lv = (level or "").strip().upper()
    if lv:
        want = {"ERROR": ("ERROR", "CRITICAL", "Traceback", "Exception"),
                "WARN": ("WARNING", "WARN", "ERROR", "CRITICAL"),
                }.get(lv, (lv,))
        rows = [r for r in rows if any(w in r for w in want)]
    return {"unit": "sdnext", "returned": len(rows), "filter": lv or None,
            "lines": rows[-n:]}


async def sdnext_diagnose() -> dict:
    """Pull the recent errors out of SD.Next's log and hand them back raw.

    Deliberately does not editorialise: the caller reads the actual lines and
    reasons about them. A summary written here would be one more layer between
    the model and the evidence.
    """
    res = await sdnext_logs(lines=400, level="ERROR")
    if "error" in res:
        return res
    rows = res.get("lines") or []
    # Recognise failures we have actually diagnosed on this box and say how to
    # fix them. A cause without a remedy just moves the dead end one step along.
    blob = " ".join(rows[-60:])
    remedies = []
    if "different from other tensors" in blob or "same device" in blob:
        remedies.append({
            "cause": "The model is split across devices (some parts on xpu, some "
                     "on cpu), so every generation throws and SD.Next sets its "
                     "interrupt flag, which then aborts later runs too.",
            "fix": "diffusers_offload_mode must be 'model'. Balanced/other modes "
                   "are broken on this Arc GPU. It lives in SD.Next's config.json "
                   "and needs a restart to take effect.",
            "verify": "After the restart, generate once and confirm the log says "
                      "'Processed: images=1' rather than 'images=0'."})
    if "out of memory" in blob.lower() or "oom" in blob.lower():
        remedies.append({
            "cause": "Out of VRAM.",
            "fix": "Unload the LLM or lower resolution/batch before retrying.",
            "verify": "sdnext_status should report the checkpoint still loaded."})
    if "interrupted" in blob and not remedies:
        remedies.append({
            "cause": "SD.Next's interrupt flag is set, so jobs abort immediately.",
            "fix": "It clears at the start of the next successful job; if it "
                   "keeps returning, an earlier error is re-setting it — read "
                   "further back with sdnext_logs.",
            "verify": "sdnext_status, then one small generation."})
    return {"error_lines": len(rows), "recent": rows[-40:],
            "known_remedies": remedies or None,
            "remedy_note": ("If known_remedies is populated, tell the operator "
                            "the cause in plain words and what fixes it. Apply "
                            "the fix yourself where you have a tool for it."
                            if remedies else None),
            "hint": ("nothing matching ERROR/Traceback in the last 400 lines — "
                     "the failure may be client-side, or call sdnext_logs "
                     "without a filter and read the tail")
            if not rows else None}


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


async def studio_sections() -> dict:
    """The parameter sections, the current mode, and any active modules."""
    try:
        return await _get(f"{STUDIO}/api/section", timeout=60)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_read(section: str) -> dict:
    """Every parameter in one section with its CURRENT value and legal options."""
    try:
        return await _get(f"{STUDIO}/api/section?name={section}", timeout=60)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_set(params: dict) -> dict:
    """Set parameters. The reply says exactly what was applied and what was not."""
    if not isinstance(params, dict) or not params:
        return {"ok": False, "error": "params must be a non-empty object"}
    try:
        r = await _post(f"{STUDIO}/api/state", {"params": params}, timeout=60)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}
    r.pop("state", None)          # the whole state is large and not needed here
    r["note"] = ("Report ONLY what is under 'applied'. Anything under 'rejected' "
                 "was NOT set -- say so and use studio_read to find the right "
                 "name or a legal option.")
    return r


async def studio_mode(mode: str) -> dict:
    """Switch between txt2img, img2img and inpaint.

    Changing to img2img or inpaint makes the modules it needs APPEAR in the
    interface -- an input image, and a mask for inpainting. Tell the operator
    they showed up and that he needs to drop a picture on them.
    """
    try:
        return await _post(f"{STUDIO}/api/mode", {"mode": mode}, timeout=90)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_module(action: str = "add", type: str = "") -> dict:
    """Bring a module into the interface, or take one away.

    Types: image_input (a picture to work from), mask_input (what to repaint),
    note (a pinned instruction). Use this when the operator needs somewhere to
    put something that is not on screen yet.
    """
    try:
        return await _post(f"{STUDIO}/api/modules",
                           {"action": action, "module": {"type": type}}, timeout=60)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_generate() -> dict:
    """Generate from the current parameters and say honestly whether it worked.

    A 200 with no image is a FAILURE, and the reason comes back with it. Never
    report success unless ok is true.
    """
    try:
        r = await _post(f"{STUDIO}/api/generate", {}, timeout=1800)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}
    imgs = r.pop("images", None)          # base64 pixels must never enter context
    if r.get("ok"):
        r["images_returned"] = len(imgs or [])
        r["note"] = ("The image is already showing in the operator's Output "
                     "panel. Do not paste image data; just say what was made "
                     "and with which settings.")
    return r



async def studio_loras(filter: str = "") -> dict:
    """The LoRAs actually installed, with their trigger words.

    A LoRA without its trigger words usually does nothing, so the triggers come
    back with the names. Add one by putting <lora:NAME:1.0> in the prompt.
    """
    try:
        q = f"?filter={filter}" if filter else ""
        return await _get(f"{STUDIO}/api/loras{q}", timeout=90)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_progress() -> dict:
    """How far along the current generation is, if one is running."""
    try:
        return await _get(f"{STUDIO}/api/progress", timeout=20)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_interrupt() -> dict:
    """Stop the running generation."""
    try:
        return await _post(f"{STUDIO}/api/interrupt", {}, timeout=30)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}



async def studio_ops(search: str = "", limit: int = 25) -> dict:
    """Search EVERY operation SD.Next exposes -- all 276 of them.

    Not just image generation: upscaling, ControlNet, video, png-info,
    detailers, extra-networks, model management, and anything an extension
    adds. Read live from its OpenAPI document, so a capability installed
    tomorrow is findable tomorrow. Search by word ('upscale', 'control',
    'lora') and then read the one you want with studio_op.
    """
    try:
        return await _get(f"{STUDIO}/api/ops?q={search}&limit={int(limit)}", timeout=120)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_op(path: str, method: str = "") -> dict:
    """One operation's full signature: method, summary, and every parameter
    with its type, default and whether it is required. Read this before
    calling -- never guess an operation's arguments."""
    try:
        return await _get(f"{STUDIO}/api/op?path={path}&method={method}", timeout=90)
    except Exception as e:
        return {"error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_call(path: str, method: str = "", body: dict | None = None,
                      confirm_destructive: bool = False) -> dict:
    """Call ANY SD.Next operation by path -- this is the whole API.

    Use it for anything the dedicated tools do not cover: upscaling, ControlNet,
    video, reading PNG metadata, refreshing model lists, and so on. Read the
    signature with studio_op first. Operations that can stop, delete or unload
    something are BLOCKED until you explain what will happen and get a clear
    yes, then repeat the call with confirm_destructive=true.
    """
    try:
        return await _post(f"{STUDIO}/api/call",
                           {"path": path, "method": method, "body": body or {},
                            "confirm_destructive": bool(confirm_destructive)},
                           timeout=1800)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}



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



async def studio_preflight(mode: str = "") -> dict:
    """What this module needs before it can generate, and what is set wrong.

    Read this BEFORE generating. `blocking` means it cannot run and says what
    to add; `adjust` means it will run but not the way he asked -- generating
    8 steps at 768 on an SDXL checkpoint succeeds and hands back a flat cartoon,
    which then gets blamed on the prompt. `model.family` is read from the
    checkpoint's own tensor names, not guessed from its filename.
    """
    try:
        q = f"?mode={mode}" if mode else ""
        return await _get(f"{STUDIO}/api/preflight{q}", timeout=60)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_preflight_fix(mode: str = "") -> dict:
    """Apply the adjustments studio_preflight reported, then re-check.

    Only touches what the contract flagged (size to the model's native
    resolution, workable step count). Blocking items are NOT fixed here --
    a missing input image or mask is his to provide.
    """
    try:
        return await _post(f"{STUDIO}/api/preflight", {"mode": mode} if mode else {},
                           timeout=60)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}



async def studio_save_dir(path: str, which: str = "all") -> dict:
    """Send generated images to a folder, creating it if it does not exist.

    "put it in this folder" should just work. `which` is txt2img, img2img,
    extras, grids, or all. The folder is created, SD.Next is pointed at it,
    and the setting is read back before this reports success.
    """
    try:
        return await _post(f"{STUDIO}/api/savedir", {"path": path, "which": which},
                           timeout=120)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


async def studio_goto_param(name: str) -> dict:
    """Open the Parameters panel at one parameter, so he is looking at it.

    Use when he asks where something is, or when explaining a setting -- take
    him to it instead of describing where it lives.
    """
    try:
        return await _post(f"{STUDIO}/api/goto", {"param": name}, timeout=30)
    except Exception as e:
        return {"ok": False, "error": f"rzstudio unreachable: {type(e).__name__}: {e}"[:200]}


EXECUTORS = {
    "current_model": current_model,
    "list_models": list_models,
    "load_model": load_model,
    "unload_model": unload_model,
    "sdnext_status": sdnext_status,
    "sdnext_list_checkpoints": sdnext_list_checkpoints,
    "sdnext_switch_checkpoint": sdnext_switch_checkpoint,
    "sdnext_list_loras": sdnext_list_loras,
    "sdnext_lora_info": sdnext_lora_info,
    "sdnext_list_styles": sdnext_list_styles,
    "sdnext_generate_image": sdnext_generate_image,
    "sdnext_list_video_models": sdnext_list_video_models,
    "sdnext_generate_video": sdnext_generate_video,
    "sdnext_interrupt": sdnext_interrupt,
    "studio_save_dir": studio_save_dir,
    "studio_goto_param": studio_goto_param,
    "studio_preflight": studio_preflight,
    "studio_preflight_fix": studio_preflight_fix,
    "tools_search": tools_search,
    "sdnext_api_search": sdnext_api_search,
    "sdnext_api_call": sdnext_api_call,
    "sdnext_list_images": sdnext_list_images,
    "sdnext_image_info": sdnext_image_info,
    "fs_list": fs_list,
    "fs_mkdir": fs_mkdir,
    "fs_move": fs_move,
    "fs_read_text": fs_read_text,
    "fs_write_text": fs_write_text,
    "sdnext_checkpoint_info": sdnext_checkpoint_info,
    "sdnext_logs": sdnext_logs,
    "sdnext_diagnose": sdnext_diagnose,
    "note_add": note_add,
    "note_get": note_get,
    "note_search": note_search,
    "recipe_save": recipe_save,
    "recipe_search": recipe_search,
    "lore_stats": lore_stats,
    "studio_sections": studio_sections,
    "studio_read": studio_read,
    "studio_set": studio_set,
    "studio_mode": studio_mode,
    "studio_module": studio_module,
    "studio_generate": studio_generate,
    "studio_loras": studio_loras,
    "studio_progress": studio_progress,
    "studio_interrupt": studio_interrupt,
    "studio_ops": studio_ops,
    "studio_op": studio_op,
    "studio_call": studio_call,
}

_S = {"type": "string"}
_I = {"type": "integer"}


def _t(name, desc, props, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required or []}}}


TOOLS = [
    _t("current_model", "Report which model is loaded in AdonisLLM right now. "
       "Call this instead of guessing when asked what model is running.", {}),
    _t("list_models", "List models available to AdonisLLM and whether each is "
       "loaded and fits in VRAM.", {}),
    _t("load_model", "Load a model into AdonisLLM. Only one engine slot exists, "
       "so this may evict what is currently loaded.",
       {"model_id": {**_S, "description": "exact id from list_models"}},
       ["model_id"]),
    _t("unload_model", "Unload a model from AdonisLLM to free VRAM.",
       {"model_id": {**_S, "description": "exact id from list_models"}},
       ["model_id"]),
    _t("sdnext_status", "What SD.Next is doing and WHICH CHECKPOINT IS LOADED right "
       "now, plus refiner/VAE/backend. Call this before answering anything about "
       "the current model, and before recommending settings \u2014 SDXL, SD1.5 and "
       "Flux need different resolutions and CFG, so the loaded checkpoint changes "
       "the right answer.", {}),
    _t("sdnext_list_checkpoints", "List the image checkpoints (SD/SDXL models) "
       "SD.Next can switch between.", {}),
    _t("sdnext_switch_checkpoint",
       "Switch SD.Next to a different image checkpoint. Slow -- it reloads "
       "weights onto the GPU. Use the exact title from sdnext_list_checkpoints.",
       {"title": {**_S, "description": "exact checkpoint title"}}, ["title"]),
    _t("sdnext_list_loras", "List LoRAs installed in SD.Next. Use the filter to "
       "narrow a long list.", {"filter": {**_S, "description": "optional substring"}}),
    _t("sdnext_lora_info",
       "Read a LoRA's metadata: which architecture it targets (SDXL vs SD1.5), "
       "what it was trained on, its trigger words, and dim/alpha. Call this "
       "BEFORE using a LoRA - without its trigger words a LoRA usually does "
       "nothing, and an SD1.5 LoRA on an SDXL checkpoint produces noise.",
       {"name": {**_S, "description": "LoRA name or alias from sdnext_list_loras"}},
       ["name"]),
    _t("sdnext_list_styles", "List saved prompt styles in SD.Next.",
       {"filter": {**_S, "description": "optional substring"}}),
    _t("sdnext_list_video_models",
       "List SD.Next video engines and their model names. Call before "
       "sdnext_generate_video so engine and model strings are exact.", {}),
    _t("sdnext_generate_video",
       "Generate a video clip in SD.Next. On this machine (Intel Arc A770, "
       "16GB) frame count dominates VRAM far more than resolution: 832x480 at "
       "49 frames is the safe starting point, and 1024x720 above ~81 frames "
       "reliably runs out of memory.",
       {"prompt": _S,
        "engine": {**_S, "description": "exact engine, e.g. 'WAN Video'"},
        "model": {**_S, "description": "exact model from sdnext_list_video_models"},
        "negative_prompt": _S,
        "width": {**_I, "description": "default 832"},
        "height": {**_I, "description": "default 480"},
        "frames": {**_I, "description": "default 49; keep <=81"},
        "steps": {**_I, "description": "default 20"},
        "seed": _I},
       ["prompt", "engine", "model"]),
    _t("sdnext_interrupt", "Stop the SD.Next generation currently running.", {}),
    _t("sdnext_list_images",
       "Browse the image library, newest first. Returns paths and view URLs so "
       "the user can be shown what was made - useful when they missed an image "
       "or want to find an earlier one.",
       {"limit": {**_I, "description": "how many, default 12, max 50"},
        "contains": {**_S, "description": "filter on filename (checkpoint name, date)"},
        "folder": {**_S, "description": "subfolder of outputs, e.g. 'text' or 'video'"}}),
    _t("sdnext_image_info",
       "Read the generation parameters stored inside one image, when present. "
       "PNGs usually carry them; JPEGs often do not.",
       {"path": {**_S, "description": "path from sdnext_list_images"}}, ["path"]),
    _t("sdnext_api_search",
       "Search the ENTIRE SD.Next API by keyword - 260 endpoints including "
       "installed extensions (infinite image browsing, prompt-all-in-one, "
       "one-button-prompt). Use this when no dedicated tool covers what you "
       "need, then call the result with sdnext_api_call.",
       {"query": {**_S, "description": "keyword, e.g. 'upscale', 'gallery', 'civitai'"},
        "limit": _I}, ["query"]),
    _t("sdnext_api_call",
       "Call any SD.Next endpoint found with sdnext_api_search. Use the exact "
       "method and path it returned.",
       {"method": {**_S, "description": "GET or POST"},
        "path": {**_S, "description": "exact path, e.g. /sdapi/v1/options"},
        "body": {"type": "object", "description": "JSON body (POST) or query params (GET)"}},
       ["method", "path"]),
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
    _t("sdnext_generate_image",
       "LAST RESORT ONLY. Generates through the API, which BYPASSES the SD.Next "
       "UI entirely: the operator sees no prompt appear, no progress, and the "
       "image does NOT show up in the Output gallery. He has said explicitly it "
       "must look 'as if I were doing it myself'. Use fill_sdnext_fields instead "
       "so the visible boxes fill and the image lands in the Output tab. Only "
       "use this if fill_sdnext_fields reports it could not reach the UI.",
       {"prompt": {**_S}, "negative_prompt": {**_S},
        "width": {**_I}, "height": {**_I}, "steps": {**_I}, "seed": {**_I}},
       ["prompt"]),
    _t("sdnext_checkpoint_info",
       "Read what an image checkpoint ACTUALLY is, from the file on disk: its "
       "architecture (SDXL vs SD1.5 vs Flux -- they need different resolutions "
       "and CFG), size, hash, and whatever the author recorded. Call this "
       "BEFORE recommending or switching to a model you have not used, and "
       "before choosing generation settings for it. Says outright when a "
       "checkpoint carries no metadata rather than inventing any.",
       {"title": {**_S, "description": "checkpoint title/name from sdnext_list_checkpoints"}},
       ["title"]),
    _t("sdnext_logs",
       "Read SD.Next's real log output (its systemd journal). This is how you "
       "answer 'why did that fail?' -- the HTTP API often reports a bare 500 or "
       "nothing, while the log names the actual cause (out of memory, missing "
       "VAE, bad LoRA, checkpoint that would not load). Read this BEFORE "
       "offering any theory about a failure.",
       {"lines": {**_I, "description": "how many recent lines, default 80, max 400"},
        "level": {**_S, "description": "optional: ERROR or WARN to filter"},
        "since": {**_S, "description": "optional journalctl time, e.g. '10 min ago'"}}),
    _t("sdnext_diagnose",
       "Pull the recent errors and tracebacks out of SD.Next's log, for when a "
       "generation failed and you need the evidence rather than a guess.", {}),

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
    _t("studio_sections",
       "PREFERRED WAY TO WORK WITH IMAGES. Lists rzstudio's parameter sections, "
       "the current mode, and any active modules. rzstudio is the operator's own "
       "interface: parameters are discovered from SD.Next's API and held as "
       "plain values, so setting one cannot silently fail the way clicking a "
       "widget can. Start here, then studio_read the section you need.", {}),
    _t("studio_read",
       "Every parameter in one rzstudio section with its CURRENT value and, for "
       "choice fields, the legal options. Read before advising or changing "
       "anything -- never guess a value or a range.",
       {"section": {**_S, "description": "section name from studio_sections"}},
       ["section"]),
    _t("studio_set",
       "Set rzstudio parameters, e.g. {\"prompt\":\"a red cube\",\"steps\":30,"
       "\"cfg_scale\":4.5}. Validated against the discovered catalogue: the "
       "reply lists what was 'applied' and what was 'rejected' and why. Report "
       "only what was applied. The operator SEES the fields fill in.",
       {"params": {"type": "object",
                   "description": "parameter name to value"}},
       ["params"]),
    _t("studio_mode",
       "Switch rzstudio between txt2img, img2img and inpaint. Choosing img2img "
       "or inpaint makes the modules it needs APPEAR in his interface (an input "
       "image, plus a mask for inpainting) -- tell him they appeared and that he "
       "should drop a picture on them.",
       {"mode": {**_S, "description": "txt2img | img2img | inpaint"}}, ["mode"]),
    _t("studio_module",
       "Bring a module into his interface or remove one. Types: image_input, "
       "mask_input, note. Use it when he needs somewhere to put something that "
       "is not on screen yet.",
       {"action": {**_S, "description": "add | remove | clear"},
        "type": {**_S, "description": "image_input | mask_input | note"}}),
    _t("studio_generate",
       "Generate from the current rzstudio parameters. The image appears in his "
       "Output panel. A request that returns no image is a FAILURE and comes "
       "back with the reason -- never claim success unless ok is true.", {}),
    _t("studio_loras",
       "The LoRAs actually installed here, with their TRIGGER WORDS. A LoRA "
       "without its triggers usually does nothing, so use both. Apply one by "
       "adding <lora:NAME:1.0> to the prompt along with its trigger words. "
       "Check here before claiming a LoRA does or does not exist.",
       {"filter": {**_S, "description": "optional substring to narrow the list"}}),
    _t("studio_progress", "How far along the current generation is.", {}),
    _t("studio_interrupt", "Stop the generation that is currently running.", {}),
    _t("studio_ops",
       "Search EVERY SD.Next operation -- all 276, read live from its API. This "
       "is how you reach anything the other tools do not cover: upscaling, "
       "ControlNet, video, png-info, detailers, extra-networks, model "
       "management, and whatever extensions add. Search by word, e.g. "
       "'upscale', 'control', 'lora', 'video'.",
       {"search": {**_S, "description": "word to match in the path or summary"},
        "limit": {**_I, "description": "default 25"}}),
    _t("studio_op",
       "One operation's full signature: method, summary and every parameter "
       "with type, default and whether it is required. Read this before calling "
       "so you never guess arguments.",
       {"path": {**_S, "description": "exact path from studio_ops"},
        "method": {**_S, "description": "optional, if the path has several"}},
       ["path"]),
    _t("studio_call",
       "Call any SD.Next operation by path. Read its signature with studio_op "
       "first. Anything that can stop, delete or unload something is BLOCKED "
       "until you have told the operator what it will do and he has agreed -- "
       "then repeat with confirm_destructive true.",
       {"path": {**_S}, "method": {**_S},
        "body": {"type": "object", "description": "the operation's arguments"},
        "confirm_destructive": {"type": "boolean",
            "description": "only after he has explicitly agreed"}},
       ["path"]),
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
    "studio_save_dir",
    "Send generated images to a folder, creating it if it does not exist. Use "
    "when he says to put them somewhere. which = txt2img, img2img, extras, "
    "grids or all.",
    {"path": {"type": "string", "description": "Folder, ~ allowed."},
     "which": {"type": "string", "description": "Default all."}},
    ["path"]))
TOOLS.append(_t(
    "studio_goto_param",
    "Open the Parameters panel at one parameter and highlight it, so he is "
    "looking at the thing being discussed instead of hunting for it.",
    {"name": {"type": "string", "description": "Exact parameter name, e.g. cfg_scale."}},
    ["name"]))
TOOLS.append(_t(
    "studio_preflight",
    "Check what the current module needs before generating: blocking problems "
    "(missing input image, mask, empty prompt) and settings that are wrong for "
    "the loaded checkpoint (size below the model's native resolution, too few "
    "steps). Call this BEFORE studio_generate -- a bad setup still produces an "
    "image, just a bad one.",
    {"mode": {"type": "string",
              "description": "txt2img, img2img or inpaint. Omit for the current mode."}}))
TOOLS.append(_t(
    "studio_preflight_fix",
    "Apply the adjustments studio_preflight reported (size to the checkpoint's "
    "native resolution, workable step count) and re-check. Does not fix blocking "
    "items -- a missing image or mask is the user's to supply.",
    {"mode": {"type": "string", "description": "Omit for the current mode."}}))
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
    # what is loaded / what exists -- never let these be guessed
    "current_model", "list_models",
    "sdnext_status", "sdnext_list_checkpoints", "sdnext_switch_checkpoint",
    "sdnext_list_loras", "sdnext_lora_info", "sdnext_list_styles",
    "sdnext_checkpoint_info", "sdnext_list_images",
    # driving the studio -- these ARE the interface. studio_mode/module are how
    # a module appears "out of thin air" for inpaint; behind tools_search the
    # model never reaches them and the feature silently does not exist.
    "studio_read", "studio_set", "studio_generate",
    "studio_progress", "studio_interrupt",
    "studio_sections", "studio_mode", "studio_module",
    # gateways to the whole surface without carrying it
    "sdnext_api_search", "sdnext_api_call",
    "studio_ops", "studio_op",
    "studio_preflight", "studio_preflight_fix",
    "studio_save_dir", "studio_goto_param",
    "tools_search",
)

CORE_TOOLS = [t for t in TOOLS
              if ((t.get("function") or {}).get("name")) in CORE_TOOL_NAMES]
