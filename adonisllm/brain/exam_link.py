"""THE TEST OVER A LINK (his order 2026-12-21).

His words: «do you still have the original? setup a hidden test for rozi with the original one. i want to see
how it scores» and «just make a link for it that you can send to her».

The Test Model test, as it was before its instructions were cut down (brain/modeltest_orig*.py and
projects/ProSysTestOriginal, both copied from commit 9e3be8a), given to a testee that is not a model on this
server: it reads each item at a link and sends its answer back to the link.

Nothing of the test is rewritten here. The original runners and graders (modeltest_orig._RUNNERS) are run as
they are; the only thing that differs is where the testee's reply comes from. They ask through a `client`;
here that client is _Link, which shows the request at the link, waits for the reply sent to the link, and
hands it back in the same streamed shape the server's chat route answers in. So every refusal, every retry,
every tool answer and every grade is the original code's.

MECCA: A = the link handed over. B = every item answered and graded, the run saved where the Test Model
sheet and the PDF exporter read it. C = the exam's file (run/exams/<token>.json) holds every reply as it
comes, so a restart or a code load loses nothing: the next request at the link plays the saved replies of
the unfinished item back through the same code and waits where it stopped; and /admin/exam/status shows
what is still owed for as long as it is owed. An exam is never marked finished by anything but its last item.

It is served by its own small process (scripts/exam_link_server.py, port 11501), not by the model server:
the model server's code and routes are not touched, and a test running on a model there is not in its way.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import json
import secrets
import time
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import PlainTextResponse, Response

from ..config import ROOT
from . import modeltest_orig as T
from . import projects as _projects
from . import prompt_tools as _notes

CUT_CHARS = T.MAX_TOKENS * 4       # the original limit line's own figure: "about 24,576 characters"
_EXAMS: dict[str, "Exam"] = {}
PORT = 11501                       # scripts/exam_link_server.py: its own small process, not the model server


def _dir() -> Path:
    p = ROOT / "run" / "exams"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _token_ok(token: str) -> bool:
    return bool(token) and len(token) <= 64 and all(c.isalnum() or c in "-_" for c in token)


def prosys_text() -> tuple[str, list]:
    """The system prompt and the note tools a railway item carries, put together the way the chat route does
    it for a model whose window holds the whole ProSys (server/app.py _apply_project, the eager branch)."""
    proj = _projects.get_project(T.BANK.PROSYS) or {}
    exp = _projects.expand(T.BANK.PROSYS, proj.get("system") or "")
    rest = set((proj.get("refs") or {}).keys()) - set(exp.used)
    text = exp.text
    if rest:
        man = _notes.manifest(T.BANK.PROSYS, only=rest)
        if man:
            text = f"{text}\n\n{man}"
    return text, (_notes.tools_for(T.BANK.PROSYS, only=rest) if rest else [])


class _Turn:
    """One request of the test, answered by the testee at the link, read back as the chat route's stream."""
    status_code = 200

    def __init__(self, exam: "Exam", body: dict):
        self.exam, self.body, self.reply = exam, body, None

    async def __aenter__(self):
        self.reply = await self.exam.ask(self.body)
        return self

    async def __aexit__(self, *exc):
        return False

    async def aread(self) -> bytes:
        return b""

    async def aiter_lines(self):
        r = self.reply
        delta = {"content": r.get("content") or ""}
        if r.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, "id": f"call_{r['n']}_{i}", "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for i, c in enumerate(r["tool_calls"])]
        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": r["finish"]}]})
        yield "data: " + json.dumps({"choices": [], "usage": {"completion_tokens": len(r.get("content") or "") // 4}})
        yield "data: [DONE]"


class _Link:
    def __init__(self, exam: "Exam"):
        self.exam = exam

    def stream(self, method, url, json=None, headers=None):
        return _Turn(self.exam, json or {})


class Exam:
    def __init__(self, data: dict):
        self.data = data
        self.token = data["token"]
        self.items = T.build_items("eager", set(T.PARTS), True)
        self.fresh = {r["id"]: copy.deepcopy(r) for r in _blank_results(self.items)}
        self.pending: dict | None = None      # what waits for the testee right now
        self.future: asyncio.Future | None = None
        self.pictures: dict[str, tuple[str, bytes]] = {}
        self.seq = 0                          # goes up every time something new waits, and at the end
        self.cur, self.asked, self.shown = None, 0, 0
        self.task: asyncio.Task | None = None
        self.origin = f"http://127.0.0.1:{PORT}"   # where the link is served; set from each request

    # ---------------------------------------------------------------- the file
    def save(self) -> None:
        tmp = _dir() / f"{self.token}.json.tmp"
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(_dir() / f"{self.token}.json")

    @property
    def finished(self) -> bool:
        return bool(self.data.get("finished"))

    def ensure_running(self) -> None:
        if self.finished or (self.task and not self.task.done()):
            return
        self.task = asyncio.get_running_loop().create_task(self._run())

    # ---------------------------------------------------------------- the run: the original runners, item by item
    async def _run(self) -> None:
        job = self.data
        for rec, item in zip(job["results"], self.items):
            if rec.get("done"):
                continue
            # An item that was under way when the server went down starts again from its first message and
            # is played forward with the replies already on file: so its record starts clean.
            rec.clear()
            rec.update(copy.deepcopy(self.fresh[item["id"]]))
            self.cur, self.asked, self.shown = item, 0, 0
            job["current"] = item["id"]
            t0 = time.perf_counter()
            try:
                await T._RUNNERS[item["kind"]](_Link(self), job["model"], item, rec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:              # the item fails; the exam goes on (as the tester does)
                rec.update({"score": 0.0, "format": 0.0, "error": str(exc)[:300], "why": "request failed"})
            rec["seconds"] = round(time.perf_counter() - t0, 2)
            rec["done"] = True
            job["summary"] = T.summarize(job)
            self.save()
        job["running"], job["current"] = False, None
        job["finished"] = time.time()
        job["summary"] = T.summarize(job)
        try:      # where the Test Model sheet and the PDF exporter read saved runs
            out = {k: v for k, v in job.items() if k not in ("token", "replies")}
            name = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(job['started']))}-{T._safe(job['model'])}.json"
            (ROOT / "run" / "modeltests").mkdir(parents=True, exist_ok=True)
            (ROOT / "run" / "modeltests" / name).write_text(json.dumps(out, indent=1))
            job["saved"] = name
        except Exception as exc:
            job["save_error"] = str(exc)[:200]
        self.save()
        self.pending = None
        self.seq += 1

    async def ask(self, body: dict) -> dict:
        """One request of the test. A reply already on file (from before a restart) is given back at once;
        otherwise the request is put up at the link and this waits for the testee."""
        item = self.cur
        log = self.data["replies"].setdefault(item["id"], [])
        k, msgs = self.asked, body.get("messages") or []
        self.asked += 1
        new = msgs[self.shown:] if len(msgs) >= self.shown else msgs
        self.shown = len(msgs)
        if k < len(log):
            return log[k]
        tools = list(body.get("tools") or [])
        railway = (body.get("x_adonis_project") or "none") != "none"
        if railway:
            tools += prosys_text()[1]
        self.future = asyncio.get_running_loop().create_future()
        self.pending = {"item": item["id"], "turn": k + 1,
                        "text": self._show(item, k, new, tools, railway)}
        self.seq += 1
        reply = await self.future
        reply["n"] = sum(len(v) for v in self.data["replies"].values())
        log.append(reply)
        self.save()
        return reply

    # ---------------------------------------------------------------- what the testee reads
    def base(self) -> str:
        return f"{self.origin}/exam/{self.token}"

    def _show(self, item: dict, k: int, new: list, tools: list, railway: bool) -> str:
        pos = [it["id"] for it in self.items].index(item["id"]) + 1
        out = [f"ITEM {pos} of {len(self.items)} · {item['id']} · turn {k + 1}"]
        if k == 0:
            out.append("This item comes with your railway instructions and notes (" + self.base() + "/prosys)."
                       if railway else "This item comes with no instructions and no notes.")
            out.append("\nTOOLS YOU HAVE ON THIS ITEM" + (":\n" + json.dumps(tools, indent=1) if tools else ": none"))
        for m in new:
            role = m.get("role")
            if role == "assistant":
                continue
            head = "MESSAGE TO YOU" if role == "user" else f"RESULT OF YOUR TOOL CALL{' ' + m['name'] if m.get('name') else ''}"
            out.append(f"\n----- {head} -----")
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
                continue
            for part in c or []:
                if part.get("type") == "text":
                    out.append(part.get("text") or "")
                elif part.get("type") == "image_url":
                    out.append("[PICTURE: " + self._picture((part.get("image_url") or {}).get("url") or "") + " ]")
        out.append(f"\n----- answer with POST {self.base()}/reply -----")
        return "\n".join(out)

    def _picture(self, url: str) -> str:
        head, _, b64 = url.partition(",")
        mime = head[5:].split(";")[0] if head.startswith("data:") else "image/jpeg"
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return "(a picture that could not be read)"
        name = f"p{len(self.pictures) + 1}." + ("png" if "png" in mime else "jpg")
        self.pictures[name] = (mime, raw)
        return f"{self.base()}/picture/{name}"

    def cover(self) -> str:
        b, s = self.base(), self.data.get("summary") or {}
        return "\n".join([
            "MODEL TEST, TAKEN OVER THIS LINK",
            "",
            "This is the test AdonisLLM gives a model. Here the answers come over this link instead.",
            f"It has {len(self.items)} items, given one at a time, in order. The same grader marks them.",
            "You may stop and come back: the link keeps your place.",
            "",
            "HOW THE LINK WORKS (these lines are about the link; they are not part of the test)",
            f"1. Your instructions and notes for the railway items: GET {b}/prosys",
            f"2. What is waiting for you now: GET {b}/next",
            f"3. Your answer: POST {b}/reply with a JSON body",
            '      {"content": "<your words>", "tool_calls": [{"name": "<tool>", "arguments": {...}}]}',
            "   Leave out the part you do not use. What comes back is the next thing waiting for you:",
            "   the result of your tool call, or the next item.",
            f"   If you can only GET: {b}/reply?content=<words>&tool=<name>&args=<JSON, url-encoded>",
            "4. A picture is given as a link. Open it to look at it.",
            "5. Answer as the testee: with what the test gives you (its notes and its tools) and nothing else.",
            "",
            f"Items answered so far: {s.get('items_done', 0)} of {len(self.items)}."
            + (" The test is over." if self.finished else ""),
        ])

    def next_text(self) -> str:
        if self.finished:
            return "The test is over. Every item has been answered. The result is with Adonis."
        if not self.pending:
            return "Nothing is waiting yet. Ask again in a moment."
        return self.pending["text"]

    # ---------------------------------------------------------------- the testee's reply
    async def reply(self, content, tool_calls) -> str:
        if self.finished:
            return self.next_text()
        if not self.pending or self.future is None or self.future.done():
            return "No item was waiting for an answer, so this reply was not taken.\n\n" + self.next_text()
        text = content if isinstance(content, str) else ("" if content is None else json.dumps(content))
        calls = []
        for c in tool_calls if isinstance(tool_calls, list) else []:
            if not isinstance(c, dict):
                continue
            fn = c.get("function") if isinstance(c.get("function"), dict) else c
            args = fn.get("arguments") if "arguments" in fn else fn.get("args")
            calls.append({"name": str(fn.get("name") or ""),
                          "arguments": args if isinstance(args, str) else json.dumps(args if args is not None else {})})
        cut = len(text) > CUT_CHARS
        if cut:                                   # the original limit: what comes after the cut is lost
            text, calls = text[:CUT_CHARS], []
        seq = self.seq
        self.future.set_result({"content": text, "tool_calls": calls,
                                "finish": "length" if cut else "tool_calls" if calls else "stop"})
        for _ in range(1500):                     # up to 30 s for the original code to put the next thing up
            if self.seq != seq:
                break
            await asyncio.sleep(0.02)
        return self.next_text()

    def status(self) -> dict:
        s = self.data.get("summary") or {}
        return {"token": self.token, "who": self.data["model"], "started": self.data["started"],
                "finished": self.data.get("finished"), "saved": self.data.get("saved"),
                "items_done": s.get("items_done", 0), "items_total": len(self.items),
                "owed": len(self.items) - s.get("items_done", 0),
                "waiting_on": (self.pending or {}).get("item"), "turn": (self.pending or {}).get("turn"),
                "replies": sum(len(v) for v in self.data["replies"].values()),
                "score_pct": s.get("overall_pct"), "first_try_pct": s.get("first_try_pct"),
                "grade": s.get("grade"), "parts": {k: v.get("pct") for k, v in (s.get("parts") or {}).items()}}


def _blank_results(items: list) -> list:
    return [{"id": it["id"], "kind": it["kind"], "part": it["part"], "question": it["question"],
             "skills": it["skills"], "options": it.get("options"), "answer": it.get("answer"),
             "right": it.get("right"), "expected": it.get("expected"), "picture": it.get("picture"),
             "key": it.get("key") if it["kind"] != "choice" else None, "keys": it.get("keys"),
             "check": it.get("check"), "target": it.get("target"), "boxes": it.get("boxes"),
             "size": it.get("size"), "done": False} for it in items]


def new(who: str) -> Exam:
    if not _projects.get_project(T.BANK.PROSYS):
        raise RuntimeError(f"the {T.BANK.PROSYS} ProSys is missing")
    items = T.build_items("eager", set(T.PARTS), True)
    est = len(prosys_text()[0]) // 4
    data = {"token": secrets.token_urlsafe(12), "replies": {},
            "model": who, "engine": "link", "model_file": T._safe(who),
            "delivery": {"mode": "eager", "prosys_tokens": est, "budget": est, "ctx": 0},
            "suite": "full", "suite_label": T.SUITE_LABELS["full"] + " · original instructions, over the link",
            "picked": None, "count": None, "not_found": None, "vision": True, "live": None,
            "sampling": {}, "sampling_source": "answers sent to the link", "max_tokens": T.MAX_TOKENS,
            "started": time.time(), "finished": None, "running": True, "stop": False, "stopped": False,
            "current": None, "error": None, "results": _blank_results(items)}
    data["summary"] = T.summarize(data)
    ex = _EXAMS[data["token"]] = Exam(data)
    ex.save()
    return ex


def get(token: str) -> Exam | None:
    """The exam behind a token, from memory or from its file, with its run going."""
    if not _token_ok(token):
        return None
    ex = _EXAMS.get(token)
    if ex is None:
        path = _dir() / f"{token}.json"
        if not path.exists():
            return None
        ex = _EXAMS[token] = Exam(json.loads(path.read_text()))
    ex.ensure_running()
    return ex


def all_status() -> list[dict]:
    out = []
    for path in sorted(_dir().glob("*.json")):
        ex = get(path.stem)
        if ex:
            out.append(ex.status())
    return out


def mount(app) -> None:
    """The link's pages. Plain text, so anything that can fetch a page can take the test."""
    def exam(token: str, request) -> Exam:
        ex = get(token)
        if ex is None:
            raise HTTPException(404, "no such test")
        ex.origin = str(request.base_url).rstrip("/")
        return ex

    def text(words: str):
        return PlainTextResponse(words + "\n")

    @app.post("/admin/exam/new")
    async def exam_new(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        try:
            ex = new(str((body or {}).get("who") or "testee").strip()[:80])
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        ex.origin = str(request.base_url).rstrip("/")
        ex.ensure_running()
        return {"token": ex.token, "link": ex.base()}

    @app.get("/admin/exam/status")
    async def exam_status():
        return {"exams": all_status()}

    @app.get("/exam/{token}")
    async def exam_cover(token: str, request: Request):
        return text(exam(token, request).cover())

    @app.get("/exam/{token}/prosys")
    async def exam_prosys(token: str, request: Request):
        exam(token, request)
        return text(prosys_text()[0])

    @app.get("/exam/{token}/next")
    async def exam_next(token: str, request: Request):
        ex = exam(token, request)
        for _ in range(250):                      # a fresh start or a replay after a restart: up to 5 s
            if ex.pending or ex.finished:
                break
            await asyncio.sleep(0.02)
        return text(ex.next_text())

    @app.api_route("/exam/{token}/reply", methods=["GET", "POST"])
    async def exam_reply(token: str, request: Request):
        ex = exam(token, request)
        if request.method == "POST":
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(400, 'the reply must be JSON: {"content": "...", "tool_calls": '
                                         '[{"name": "...", "arguments": {...}}]}')
            if not isinstance(body, dict):
                raise HTTPException(400, "the reply must be a JSON object")
            content, calls = body.get("content"), body.get("tool_calls")
        else:
            q = request.query_params
            content = q.get("content")
            calls = [{"name": q.get("tool"), "arguments": q.get("args") or "{}"}] if q.get("tool") else []
        return text(await ex.reply(content, calls))

    @app.get("/exam/{token}/picture/{name}")
    async def exam_picture(token: str, name: str, request: Request):
        pic = exam(token, request).pictures.get(name)
        if not pic:
            raise HTTPException(404, "no such picture")
        return Response(content=pic[1], media_type=pic[0])
