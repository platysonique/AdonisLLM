"""MANAGED CONTEXT — a model that never truncates its own instructions.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

OPERATOR SPEC 2026-09-22: "a checkbox when loading a model that auto-clears
context so it never fails on a full window"; it must "specify how much context
to reserve so that it never forgets its job/truncates its own instructions";
"is there a way to reserve a part of the context to never clear and keep the
rest of the context rolling?" -- yes, and that is the spine of this module.

THE SHAPE. The window is two parts:

    [ reserved -- the head, pinned, never rolled ][ rolling -- everything else ]

The head is the system prompt plus whatever the chat template renders with it,
TOOL SCHEMAS INCLUDED. Everything after it rolls. Three layers keep it inside
the window, cheapest first:

  (a) mid-generation  the child's own --context-shift, pinned by n_keep
  (b) between requests the condense: old tool results -> a state note
  (c) between tasks    an explicit boundary, never a guess

WHY THE RESERVE IS MEASURED ON THE RENDERED PROMPT. llama.cpp's n_keep counts
RENDERED tokens from position 0 -- template markup included -- and discards from
position n_keep (server-context.cpp:2908-2925). Measure the raw text instead and
the reserve comes out short, the child rolls away the back of the instructions,
and nothing errors: the model quietly forgets its job. MEASURED 2026-09-22 on a
live child: a 17-token system prompt renders to 35 tokens. Kaimera's own record
is the same bug an order of magnitude larger -- with the tool schemas left out
of the render, 5,874 of a 24,400-token prompt went uncounted and the two
children diverged near the top (kaimera.py:290-316, measured 09-19).

Rozi's head on a local house is ~12,000 rendered tokens, of which the 66 tool
schemas are ~9,700. Four fifths of the reserve is the schemas. Anything that
measures the system prompt alone is wrong by a factor of five.

NO REGEX ANYWHERE (house law). Every string test here is containment or a split.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# The four honest states of layer (a).
#
# /props does NOT report ctx_shift -- MEASURED 2026-09-22 on a live child: no
# key at top level or in default_generation_settings mentions shifting. So the
# state is DERIVED from what we passed plus the child's own startup words. It is
# never a bare "on", because the child disables shifting by itself in two cases
# and only warns to its log (server-context.cpp:1174-1189).
# --------------------------------------------------------------------------
SHIFT_OFF = "off (not requested)"
SHIFT_VISION = "off (vision)"
SHIFT_ON = "on (requested; no refusal seen)"
_REFUSED = "refused by child: "

# the child's own words when it turns shifting off -- substring, never regex
_CHILD_REFUSALS = (
    "ctx_shift is not supported by multimodal",
    "ctx_shift is not supported by this context",
)


def shift_state(requested: bool, vision: bool, child_log: str) -> str:
    """One of four honest values. `child_log` is the child's startup output."""
    if not requested:
        return SHIFT_OFF
    if vision:
        return SHIFT_VISION            # we passed an mmproj; the child will refuse
    low = (child_log or "").lower()
    for phrase in _CHILD_REFUSALS:
        if phrase in low:
            return _REFUSED + _refusal_line(child_log, phrase)
    return SHIFT_ON


def _refusal_line(text: str, phrase: str) -> str:
    """The child's own sentence, so the UI quotes it rather than paraphrasing."""
    low = (text or "").lower()
    at = low.find(phrase)
    if at < 0:
        return phrase
    start = low.rfind("\n", 0, at) + 1
    end = low.find("\n", at)
    line = text[start:(end if end > 0 else len(text))]
    return line.strip() or phrase


def shift_is_live(state: str) -> bool:
    return state == SHIFT_ON


# --------------------------------------------------------------------------
# The reserve.
# --------------------------------------------------------------------------
AUTO = "auto"
SLACK = 64          # room for a BOS and the odd template token, per the plan


def resolve_reserve(wanted, measured: int) -> int:
    """`wanted` is int | "auto" | None. `measured` is the RENDERED head.

    "auto" is the measurement plus slack. An explicit number is honoured as the
    operator gave it -- including one BELOW the measurement, because refusing to
    obey him silently is worse than an under-reserve he chose; the caller warns.
    """
    if wanted in (None, "", AUTO):
        return max(0, int(measured)) + SLACK
    try:
        return max(0, int(wanted))
    except (TypeError, ValueError):
        return max(0, int(measured)) + SLACK


def reserve_warning(reserve: int, measured: int) -> str | None:
    """Plain sentence when an explicit reserve is smaller than the head."""
    if measured and reserve < measured:
        return (f"Your instructions are {measured:,} tokens but the reserve is "
                f"{reserve:,} — the model will forget the last "
                f"{measured - reserve:,} tokens of them. Raise the reserve to "
                f"{measured + SLACK:,} or leave it on auto.")
    return None


def refuse_reserve(reserve: int, ctx: int) -> str | None:
    """A reserve may never eat more than half the window. Plain sentence."""
    if ctx and reserve > ctx // 2:
        return (f"The reserve ({reserve:,} tokens) is more than half this "
                f"model's window ({ctx:,} tokens). Give it a bigger context or "
                f"a smaller reserve — as set, there would be no room left to "
                f"hold a conversation.")
    return None


def refuse_multi(n: int | None) -> str | None:
    """Managed models cannot serve n > 1 -- a shift on a shared-prompt task
    kills the request outright (server-context.cpp:2901-2905; child tasks exist
    only when n_cmpl > 1, :4305). Refuse in words, before it dies mid-answer."""
    if n and int(n) > 1:
        return ("This model is managing its own context, which cannot be "
                "combined with asking for several answers at once. Request one "
                "answer, or turn context management off for this model.")
    return None


# --------------------------------------------------------------------------
# The budget.
# --------------------------------------------------------------------------
CONDENSE_AT = 0.70      # start the background condense here
MUST_FIT_AT = 0.85      # by here a note should be READY (never a reason to force one)
MARGIN = 64


def answer_room(max_tokens: int | None, server_cap: int | None) -> int:
    """How much of the window the answer needs. The request's own max_tokens,
    else the server's runaway cap -- so there is a number in every case and the
    policy never guesses (schemas.py substitutes the cap when max_tokens is
    absent, so this mirrors what the child will actually be told)."""
    for v in (max_tokens, server_cap):
        if v and int(v) > 0:
            return int(v)
    return 512


def rolling_budget(ctx: int, reserve: int, room: int) -> int:
    """Tokens available to the conversation after the head and the answer."""
    return max(0, int(ctx) - int(reserve) - int(room) - MARGIN)


def n_discard_for(ctx: int, reserve: int) -> int:
    """How much the child throws away when it rolls. llama.cpp's default is
    HALF the rolling part (server-context.cpp:2917); a quarter keeps more of the
    task the model is in the middle of, which is the point of the feature."""
    return max(1, (int(ctx) - int(reserve)) // 4)


@dataclass
class Budget:
    ctx: int
    reserve: int
    room: int
    prompt_tokens: int

    @property
    def rolling(self) -> int:
        return rolling_budget(self.ctx, self.reserve, self.room)

    @property
    def fits(self) -> bool:
        return self.prompt_tokens + self.room + MARGIN <= self.ctx

    @property
    def should_condense(self) -> bool:
        """Past the start line -- schedule the note in the background."""
        return self.ctx > 0 and self.prompt_tokens >= self.ctx * CONDENSE_AT

    @property
    def must_condense(self) -> bool:
        """Fold ONLY when the prompt genuinely will not fit.

        This used to also force a fold at 85% of the window. MEASURED
        2026-09-22 on a real 28,812-token thread in a 32,768-token window: it
        fit with 3,700 tokens to spare, the 85% rule folded it anyway, and the
        fold CORRUPTED A DATE -- the same question answered "Snowflake World
        Tour Dallas - Sep 22, 2026" unfolded and "September 25, 2026" folded.
        A fold that was not needed cost a fact, and a confidently wrong date is
        worse than a missing one.

        Preparing early is the 70% line's job (CONDENSE_AT, in the read gap,
        where it is free). Forcing is only ever correct when there is no room.
        """
        return not self.fits


def head_too_big(reserve: int, ctx: int, room: int) -> str | None:
    """The one refusal that stays correct under manage_context: the HEAD alone
    does not fit. Everything else rolls or condenses instead of refusing."""
    if ctx and reserve + room + MARGIN > ctx:
        return (f"This model's instructions are {reserve:,} tokens and it needs "
                f"{room:,} to answer, which is more than its {ctx:,}-token "
                f"window can hold. Load it with a bigger context, or give it "
                f"shorter instructions.")
    return None


# --------------------------------------------------------------------------
# Layer (b) -- the condense.
#
# WHAT GETS EATEN, AND IN WHAT ORDER. Measured shape of a real tool loop: most
# of an old window is OLD TOOL RESULTS, not dialogue (a page read is ~20k chars,
# a sheet answer 428 KB before the caller clips it). So results go first, then
# the calls that produced them, then old dialogue. The head is never touched and
# the last turns are never touched.
#
# THE NOTE MUST KEEP THE CONCRETE. MEASURED 2026-09-22 (Test 2): a 0.6B asked to
# summarise a 3.5k-token tool loop wrote "found all events" -- it kept the shape
# and dropped every fact. For a brain that has to name rows back, that is a
# silent data loss, so the instruction below is fixed in the engine rather than
# left to a caller, and which model writes the note stays a server choice.
# --------------------------------------------------------------------------
CONDENSE_INSTRUCTION = (
    "You are compressing the older part of a working transcript so the work can "
    "continue. Write plain prose, at most about 120 tokens.\n"
    "KEEP every name, date, number, email address, id, row, file path and exact "
    "value that appears. Keep what was asked, what was done, what the results "
    "established, and what is still open.\n"
    "DROP nothing concrete. Do not write 'found all events' or 'various items' "
    "or any other summary that loses the facts — if you cannot keep a fact, keep "
    "the fact and drop the wording around it.\n"
    "Write only the note. No preamble, no heading, no closing remark.\n"
    "NEVER write about the transcript or about this task. 'The transcript "
    "contains a mix of event details', 'no concrete facts were included', "
    "'the user requested...' — all of that is a FAILED note. If the material "
    "looks like nothing but rows, keep the rows' names, dates and numbers. "
    "If you truly find nothing to keep, write the single word: NOTHING."
)

# WHOSE WORDS A NOTE IS. MEASURED 2026-09-22: the fold kept the first turn
# verbatim ("**Snowflake World Tour Dallas** - Tuesday, September 22, at 8:00
# AM.") and the model still answered "I don't have that conversation history --
# this is a new body and the earlier turns don't carry over". The notes were
# being injected as role "user", so the model's own history arrived wearing the
# operator's voice and read as somebody telling it about a DIFFERENT session.
# It did not even call a tool, because it believed it.
#
# A note is the model's record of ITS OWN turns in THIS thread. It goes in as an
# assistant message, in the first person. A folded tool RESULT still keeps role
# "tool" -- that one was already whose it claimed to be.
# Terse and parenthetical ON PURPOSE. A fluent sentence gets parroted: MEASURED
# 2026-09-22, with the prefix "Earlier in this same conversation I established:"
# the model opened its ANSWER with that exact sentence. A note must be readable
# as the model's own earlier turn without handing it a phrase to repeat.
NOTE_PREFIX = "(condensed) "


def _kind(m) -> str:
    """result | call | dialogue -- from the message's own shape."""
    role = (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) or ""
    if role == "tool":
        return "result"
    tc = (m.get("tool_calls") if isinstance(m, dict)
          else getattr(m, "tool_calls", None))
    if tc:
        return "call"
    return "dialogue"


@dataclass
class CondensePlan:
    """Which messages to replace, in the order they should be eaten."""
    indices: list[int] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    est_tokens_freed: int = 0

    def __bool__(self) -> bool:
        return bool(self.indices)


def plan_condense(messages, keep_last: int, over_by: int,
                  cost, pinned: int = 1) -> CondensePlan:
    """Pick the oldest messages to condense, results first, then calls, then
    dialogue, until `over_by` tokens are freed.

    messages[:pinned] are NEVER eligible. `pinned` is 1 by default -- just the
    head (system prompt + tool schemas), pinned by the reserve. When a held-notes
    region sits right after the head (plan_held), the caller raises `pinned` to
    cover it too, so a note the model opened is held WHOLE and never condensed.
    The last `keep_last` messages are never eligible either: the turn in progress.

    `cost(message) -> int` is how the caller counts tokens; this module does not
    tokenize, so the same tokenizer that measured the reserve measures this.
    """
    plan = CondensePlan()
    n = len(messages)
    last_eligible = n - int(keep_last)
    if last_eligible <= pinned or over_by <= 0:
        return plan
    freed = 0
    for wanted in ("result", "call", "dialogue"):
        for i in range(pinned, last_eligible):   # messages[:pinned] = head (+ held region) are never eaten
            if i in plan.indices:
                continue
            if _kind(messages[i]) != wanted:
                continue
            plan.indices.append(i)
            plan.kinds.append(wanted)
            freed += max(0, int(cost(messages[i])))
            if freed >= over_by:
                plan.est_tokens_freed = freed
                plan.indices.sort()
                return plan
    plan.est_tokens_freed = freed
    plan.indices.sort()
    return plan


def apply_note(messages, plan: CondensePlan, note: str) -> list:
    """Rebuild the message list with the condensed part replaced by one note.

    A tool RESULT keeps its role and its tool_call_id -- the id pairing must
    survive or a strict client rejects the history for referring to a call whose
    result vanished. Only its content is replaced. Calls and dialogue collapse
    into the single note, inserted where the first of them was.
    """
    if not plan:
        return list(messages)
    eaten = set(plan.indices)
    out, placed = [], False
    for i, m in enumerate(messages):
        if i not in eaten:
            out.append(m)
            continue
        if _kind(m) == "result":
            d = dict(m) if isinstance(m, dict) else {
                "role": getattr(m, "role", "tool"),
                "content": getattr(m, "content", ""),
                "tool_call_id": getattr(m, "tool_call_id", None),
            }
            d["content"] = NOTE_PREFIX + note
            out.append(d)                      # role + tool_call_id preserved
        elif not placed:
            out.append({"role": "assistant", "content": NOTE_PREFIX + note})
            placed = True
    return out


# --------------------------------------------------------------------------
# THE FROZEN FOLD (operator, 2026-09-22: "Why are you suggesting we go
# backwards?" — build forward).
#
# WHY IT EXISTS. The first version re-derived the fold on EVERY request. As the
# thread grew the chosen set changed, so the note changed, so the prompt's
# prefix changed, so the engine re-read the whole folded prompt every single
# time: MEASURED 36-92 s per round on a real errand, where the same rounds cost
# seconds before the first fold.
#
# Worse, and this is what actually broke it: the amount to be folded grows with
# the thread while a fixed note budget does not. MEASURED at her scale, one note
# capped at 200 tokens was asked to hold
#     5,392 -> 16,392 -> 41,392 -> 70,800 tokens
# as the thread grew — 354 : 1 at the end. The first turn's fact was not eroded
# by repeated passes; it was crushed in one. The run could not answer a question
# about its own opening turn.
#
# HOW MUCH A NOTE CAN ACTUALLY HOLD — MEASURED 2026-09-22 on 60 rows of real
# shape (name, venue, date, count, contact) inside a 10.7k-token slice, counting
# rows whose NAME AND DATE both survive:
#     budget  200 =  54:1 ->  5/60      (names 31, dates 5 — it keeps names and
#     budget  400 =  27:1 -> 15/60       drops dates, which is the field she is
#     budget  800 =  13:1 -> 28/60       most often asked about)
#     budget 1600 =   7:1 -> 49/60
# Survival is roughly linear in budget and never complete. So the slice is
# BOUNDED and the budget is PROPORTIONAL: a note is never handed more than it
# can hold, and more history means more notes, not a tighter squeeze.
#
# NOTES CHAIN AND ARE NEVER RE-SUMMARISED. Each note is written once, from
# ORIGINAL turns, and carried forward verbatim. Each is its own message, so
# adding one leaves every earlier note byte-identical and the engine re-reads
# only from the new note onward instead of from the top.
# --------------------------------------------------------------------------
import hashlib

SLICE_TOKENS = 8192      # most ORIGINAL tokens one note may be asked to hold
NOTE_RATIO = 8           # ~8:1 kept 49/60 rows; 13:1 kept 28/60
NOTE_MIN, NOTE_MAX = 256, 1024


def note_budget(slice_tokens: int) -> int:
    """How many tokens this note may use, from how much it must hold."""
    return max(NOTE_MIN, min(NOTE_MAX, int(slice_tokens) // NOTE_RATIO))


def span_signature(messages, upto: int, pinned: int = 1) -> str:
    """Fingerprint of messages[pinned:upto] — the span a frozen fold covers.

    `pinned` is 1 by default (just the head). A held-notes region raises it so
    the fold's covered span starts after the region, never inside it.

    CHECKED on every request, never assumed. Freezing is only valid while the
    client keeps resending the same older turns; if it ever edits or reorders
    them, a frozen boundary would fold the wrong ones and the model would answer
    about a conversation that did not happen.
    """
    h = hashlib.sha256()
    for m in list(messages)[max(1, int(pinned)):max(1, int(upto))]:
        role = (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) or ""
        content = (m.get("content") if isinstance(m, dict)
                   else getattr(m, "content", "")) or ""
        h.update(role.encode("utf-8", "replace"))
        h.update(b"\x1f")
        h.update(str(content).encode("utf-8", "replace"))
        h.update(b"\x1e")
    return h.hexdigest()


@dataclass
class FrozenFold:
    """What is folded, frozen, and appended to."""
    upto: int = 1                                  # messages[pinned:upto] are covered
    notes: list[str] = field(default_factory=list)  # chained, oldest first
    sig: str = ""
    covered_tokens: int = 0
    pinned: int = 1                                # messages[:pinned] = head (+ held region), kept verbatim

    def __bool__(self) -> bool:
        return bool(self.notes)

    def valid_for(self, messages) -> bool:
        return bool(self.notes) and self.sig == span_signature(messages, self.upto, self.pinned)


def apply_frozen(messages, fold: "FrozenFold") -> list:
    """[head (+ held region)] + [one message per note] + [the turns after the fold].

    `fold.pinned` messages are kept verbatim at the front (1 by default = just the
    head; more when a held-notes region sits after the head). One message PER note,
    deliberately: a combined message would change its own text every time a note is
    added and invalidate the whole prefix. Separate messages append, so everything
    before the new note stays byte-identical.
    """
    if not fold:
        return list(messages)
    pinned = max(1, int(getattr(fold, "pinned", 1)))
    out = list(messages)[:pinned] if messages else []
    for i, note in enumerate(fold.notes):
        out.append({"role": "assistant",
                    "content": f"{NOTE_PREFIX}[{i + 1}] {note}"})
    out.extend(list(messages)[fold.upto:])
    return out


# --------------------------------------------------------------------------
# THE HELD-NOTES REGION (operator, 2026-12-25: "Can we make specific parts of
# context isolated for replacement based on what the model is doing? ... Can we
# intelligently KEEP specific parts and get rid of others?" and the defrag/live-
# swap thread). A third part between the pinned head and the talk that holds,
# WHOLE, the notes the model itself opened, and swaps them.
#
# A note "enters" only because the model opened it: read_prompt_ref is the one
# tool whose result is a note body (prompt_tools.py). Nothing guesses on the
# model's behalf. A held note is kept whole and is NEVER condensed (it lives in
# the pinned span). Several are held at once, up to a SHARE of the window -- the
# same eager_prompt_ctx_fraction that already governs how much of the window
# notes may take, reused, not a new number. When that share is full the note
# unused longest LEAVES, whole (its call+result pair drops from the prompt), and
# the model can open it again.
#
# WHY A PAIR MOVES, NOT A LONE RESULT. A read_prompt_ref result is a tool-role
# message that MUST follow the assistant message that made the call, or the chat
# template renders a broken/refused prompt. So the (call, result) pair moves as a
# unit to just after the head; nothing the model said or was told is dropped or
# doubled. Only a SINGLE-PURPOSE open is lifted -- an assistant message whose one
# tool call is read_prompt_ref -- so a mixed multi-tool turn is left in the talk
# untouched and keeps working exactly as today.
#
# NO REGEX (house law): arguments are read with json, names by equality.
# --------------------------------------------------------------------------
import json as _json

READ_REF_TOOL = "read_prompt_ref"      # prompt_tools.TOOL_NAMES[1]; its result is a note body


def _tool_calls(m):
    return (m.get("tool_calls") if isinstance(m, dict)
            else getattr(m, "tool_calls", None)) or []


def _call_id(m):
    return (m.get("tool_call_id") if isinstance(m, dict)
            else getattr(m, "tool_call_id", None))


def _ref_open(m):
    """If `m` is an assistant message whose ONLY tool call opens a prompt ref,
    return (call_id, ref_name); else None. A mixed multi-tool turn returns None
    and is left in the talk."""
    tcs = _tool_calls(m)
    if len(tcs) != 1:
        return None
    tc = tcs[0]
    fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
    if (fn.get("name") or "") != READ_REF_TOOL:
        return None
    cid = tc.get("id") if isinstance(tc, dict) else None
    name = ""
    try:
        name = (_json.loads(fn.get("arguments") or "{}") or {}).get("name") or ""
    except (ValueError, TypeError):
        name = ""
    return (cid, name) if cid else None


def held_pairs(messages):
    """(call_index, result_index, ref_name) for each single-purpose read_prompt_ref
    open whose result is present, oldest first. Both halves required; an open with
    no result yet (the turn in flight) is left alone."""
    opens = {}
    for i, m in enumerate(messages or []):
        got = _ref_open(m)
        if got:
            opens[got[0]] = (i, got[1])
    pairs = []
    for j, m in enumerate(messages or []):
        cid = _call_id(m)
        if cid and cid in opens:
            ci, name = opens[cid]
            if ci < j:                       # result follows its call, as the template needs
                pairs.append((ci, j, name))
    pairs.sort()
    return pairs


@dataclass
class HeldPlan:
    messages: list = field(default_factory=list)   # reordered: head + kept pairs + talk (evicted dropped)
    pinned: int = 1                                 # messages[:pinned] = head + held region
    boundaries: list = field(default_factory=list)  # message counts a staged read should end at
    kept: list = field(default_factory=list)        # ref names held, oldest first
    dropped: list = field(default_factory=list)     # ref names that left this pass

    def __bool__(self) -> bool:
        return self.pinned > 1


def plan_held(messages, share_tokens: int, cost) -> HeldPlan:
    """Reorder so the notes the model opened sit WHOLE right after the head, oldest
    first (least-changing nearest the head), within `share_tokens`; evict the ones
    unused longest when the share is full. Pure: `cost(message) -> int` tokenizes.

    With no opened notes it returns the list UNCHANGED and pinned=1 -- so every path
    that is not a lazy ProSys with opened notes is byte-for-byte as before.
    """
    msgs = list(messages or [])
    if not msgs:
        return HeldPlan([], 1, [], [], [])
    pairs = held_pairs(msgs)
    if not pairs:
        return HeldPlan(msgs, 1, [1], [], [])
    costs = {(ci, ri): max(0, int(cost(msgs[ci])) + int(cost(msgs[ri]))) for ci, ri, _ in pairs}
    # keep the most-recent opens that fit the share; evict older ones. Always keep
    # at least the most recent, so one oversized note still holds rather than nothing.
    keep_flags = {}
    total = 0
    for idx in range(len(pairs) - 1, -1, -1):
        ci, ri, _ = pairs[idx]
        c = costs[(ci, ri)]
        if not keep_flags or total + c <= int(share_tokens):
            keep_flags[idx] = True
            total += c
        else:
            keep_flags[idx] = False
    kept = [pairs[i] for i in range(len(pairs)) if keep_flags.get(i)]       # oldest first
    dropped = [pairs[i] for i in range(len(pairs)) if not keep_flags.get(i)]
    held_idx = set()
    for ci, ri, _ in kept:
        held_idx.add(ci)
        held_idx.add(ri)
    gone_idx = set()
    for ci, ri, _ in dropped:
        gone_idx.add(ci)
        gone_idx.add(ri)
    head = msgs[0]
    region = []
    for ci, ri, _ in kept:                      # call then result, each pair intact
        region.append(msgs[ci])
        region.append(msgs[ri])
    talk = [m for i, m in enumerate(msgs)
            if i != 0 and i not in held_idx and i not in gone_idx]
    out = [head] + region + talk
    pinned = 1 + len(region)
    boundaries = [1 + 2 * k for k in range(len(kept) + 1)]   # after head, after each kept pair
    return HeldPlan(out, pinned, boundaries,
                    [name for _, _, name in kept], [name for _, _, name in dropped])
