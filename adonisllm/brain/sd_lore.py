"""sd_lore — what the model LEARNS about image models, and remembers.

Two stores, one file:

  SUBJECTS  one entry per checkpoint / LoRA / style. Free-text notes plus
            per-topic scores, so "this one is bad at houses" survives the
            conversation that discovered it. Scores are running averages with
            a sample count, so a single bad generation does not condemn a model
            and repeated agreement does converge.

  RECIPES   the parameters behind a generation Adonis LIKED. The point is
            rinse-and-repeat: when something works, the exact prompt, sampler,
            steps, CFG, size, checkpoint and LoRA stack get written down so it
            can be reproduced and reused instead of rediscovered.

Everything is plain JSON on disk so it is inspectable and portable, written
atomically (tmp + rename) under a lock -- a torn write here would lose
accumulated judgement that cannot be regenerated.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..config import ROOT

STORE = ROOT / "data" / "sd_lore.json"
_LOCK = threading.RLock()
MAX_NOTES_PER_SUBJECT = 200
MAX_RECIPES = 500


def _blank() -> dict:
    return {"version": 1, "subjects": {}, "recipes": []}


def _load() -> dict:
    try:
        with open(STORE, encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict) or "subjects" not in d:
            return _blank()
        d.setdefault("recipes", [])
        return d
    except (FileNotFoundError, ValueError, OSError):
        return _blank()


def _save(d: dict) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(STORE)                      # atomic


def _key(subject: str) -> str:
    """Match on the bare filename, lowercased.

    SD.Next refers to the same checkpoint as a title, a filename, and a path
    depending on which endpoint you ask, so keying on the raw string would
    scatter notes about one model across three entries.
    """
    s = (subject or "").strip().replace("\\", "/")
    s = s.rsplit("/", 1)[-1]
    for ext in (".safetensors", ".ckpt", ".gguf", ".pt", ".bin"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    if s.endswith("]") and " [" in s:       # "name [hash]"
        s = s[: s.rindex(" [")]
    return s.strip().lower()


def _subject(d: dict, subject: str, kind: str = "unknown") -> dict:
    k = _key(subject)
    s = d["subjects"].get(k)
    if s is None:
        s = {"display": subject, "kind": kind, "notes": [], "scores": {},
             "first_seen": time.time()}
        d["subjects"][k] = s
    if kind != "unknown":
        s["kind"] = kind
    return s


# --- notes -----------------------------------------------------------------
def add_note(subject: str, note: str, *, kind: str = "unknown",
             tags: list[str] | None = None, topic: str | None = None,
             score: float | None = None, author: str = "ai") -> dict:
    """Record an observation, optionally scoring the subject on one topic."""
    if not (subject or "").strip():
        return {"ok": False, "error": "subject required"}
    if not (note or "").strip() and score is None:
        return {"ok": False, "error": "need a note, a score, or both"}
    with _LOCK:
        d = _load()
        s = _subject(d, subject, kind)
        if (note or "").strip():
            s["notes"].append({"ts": time.time(), "text": note.strip()[:2000],
                               "tags": [t.strip().lower() for t in (tags or [])][:12],
                               "topic": (topic or "").strip().lower() or None,
                               "author": author})
            del s["notes"][:-MAX_NOTES_PER_SUBJECT]
        applied = None
        if score is not None and topic:
            try:
                sc = max(0.0, min(10.0, float(score)))
            except (TypeError, ValueError):
                return {"ok": False, "error": "score must be a number 0-10"}
            t = (topic or "").strip().lower()
            cur = s["scores"].get(t)
            if cur:
                # Running mean: one bad result should not condemn a model, and
                # repeated agreement should converge.
                n = cur["n"] + 1
                cur["score"] = round((cur["score"] * cur["n"] + sc) / n, 2)
                cur["n"] = n
                cur["ts"] = time.time()
            else:
                s["scores"][t] = {"score": round(sc, 2), "n": 1, "ts": time.time()}
            applied = {t: s["scores"][t]}
        elif score is not None and not topic:
            return {"ok": False, "error": "a score needs a topic (e.g. topic='houses')"}
        _save(d)
        return {"ok": True, "subject": s["display"], "key": _key(subject),
                "note_count": len(s["notes"]), "score_applied": applied}


def get(subject: str, limit: int = 20) -> dict:
    with _LOCK:
        d = _load()
        s = d["subjects"].get(_key(subject))
    if s is None:
        return {"found": False, "subject": subject,
                "hint": "nothing recorded yet — add_note writes the first entry"}
    notes = sorted(s["notes"], key=lambda n: n["ts"], reverse=True)[:limit]
    return {"found": True, "subject": s["display"], "kind": s["kind"],
            "scores": s["scores"], "note_count": len(s["notes"]),
            "notes": [{"text": n["text"], "topic": n.get("topic"),
                       "tags": n.get("tags") or [], "author": n.get("author"),
                       "when": time.strftime("%Y-%m-%d", time.localtime(n["ts"]))}
                      for n in notes]}


def search(query: str = "", topic: str = "", min_score: float | None = None,
           limit: int = 20) -> dict:
    """Find subjects by note text, topic, or score floor.

    This is how "which checkpoint should I use for houses?" gets answered from
    experience instead of from a guess.
    """
    q = (query or "").strip().lower()
    t = (topic or "").strip().lower()
    with _LOCK:
        d = _load()
    hits = []
    for key, s in d["subjects"].items():
        sc = s["scores"].get(t) if t else None
        if t and sc is None:
            continue
        if min_score is not None and (sc is None or sc["score"] < min_score):
            continue
        if q:
            blob = (key + " " + " ".join(n["text"] for n in s["notes"])).lower()
            if q not in blob:
                continue
        hits.append({"subject": s["display"], "kind": s["kind"],
                     "score": sc["score"] if sc else None,
                     "samples": sc["n"] if sc else None,
                     "scores": s["scores"],
                     "latest_note": (sorted(s["notes"], key=lambda n: n["ts"])[-1]["text"]
                                     if s["notes"] else None)})
    hits.sort(key=lambda h: (h["score"] is None, -(h["score"] or 0)))
    return {"count": len(hits), "topic": t or None, "results": hits[:limit]}


# --- recipes ---------------------------------------------------------------
def save_recipe(name: str, params: dict, *, rating: float | None = None,
                notes: str = "", tags: list[str] | None = None) -> dict:
    """Write down the parameters behind something that worked."""
    if not (name or "").strip():
        return {"ok": False, "error": "name required"}
    if not isinstance(params, dict) or not params:
        return {"ok": False, "error": "params must be a non-empty object"}
    with _LOCK:
        d = _load()
        rid = max([r.get("id", 0) for r in d["recipes"]] or [0]) + 1
        d["recipes"].append({
            "id": rid, "ts": time.time(), "name": name.strip()[:120],
            "rating": (None if rating is None else max(0.0, min(10.0, float(rating)))),
            "notes": (notes or "").strip()[:1500],
            "tags": [t.strip().lower() for t in (tags or [])][:12],
            "params": params,
        })
        del d["recipes"][:-MAX_RECIPES]
        _save(d)
    return {"ok": True, "id": rid, "name": name.strip()[:120],
            "message": "recipe saved — search_recipes finds it again"}


def search_recipes(query: str = "", tag: str = "", min_rating: float | None = None,
                   limit: int = 10) -> dict:
    q = (query or "").strip().lower()
    tg = (tag or "").strip().lower()
    with _LOCK:
        d = _load()
    out = []
    for r in reversed(d["recipes"]):
        if tg and tg not in (r.get("tags") or []):
            continue
        if min_rating is not None and (r.get("rating") or 0) < min_rating:
            continue
        if q:
            blob = json.dumps(r, ensure_ascii=False).lower()
            if q not in blob:
                continue
        out.append({"id": r["id"], "name": r["name"], "rating": r.get("rating"),
                    "tags": r.get("tags"), "notes": r.get("notes"),
                    "params": r["params"],
                    "when": time.strftime("%Y-%m-%d", time.localtime(r["ts"]))})
        if len(out) >= limit:
            break
    return {"count": len(out), "recipes": out}


def stats() -> dict:
    with _LOCK:
        d = _load()
    return {"subjects": len(d["subjects"]),
            "notes": sum(len(s["notes"]) for s in d["subjects"].values()),
            "scored_topics": sorted({t for s in d["subjects"].values()
                                     for t in s["scores"]}),
            "recipes": len(d["recipes"]), "store": str(STORE)}
