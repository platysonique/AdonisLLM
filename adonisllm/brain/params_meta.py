"""WHAT EVERY KNOB DOES, WHAT IT MAY BE, AND WHAT BREAKS IT.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

Operator orders, 2026-09-19:
  * "mouseover tooltips that explain CLEARLY WHAT EACH PARAMETER DOES along
     with a simple analogy and actual limits to what the variables can be"
  * "people don't know that you can't go past '1' on somethings - make it to
     where you can't"
  * "there are also parameters that we expose but the metadata may not properly
     communicate - they should never be 0 as this could also be catastrophic -
     instead load the closest viable variable according to dominant model family"

THE TRAP THAT MAKES THIS FILE NECESSARY. Zero is not the same as off:
  * 0 means OFF, and is safe:  top_k, min_p, presence_penalty,
    frequency_penalty, xtc_probability, dry_multiplier, repeat_last_n
  * 0 BREAKS IT, off is 1.0:   top_p, typical_p, repeat_penalty
    (top_p=0 leaves no token above the threshold; repeat_penalty=0 inverts the
     penalty and the model starts stuttering)
  * temperature=0 is legitimate (greedy) and has NO upper bound in llama.cpp

LIMITS ARE NOT INVENTED. Every `lo`/`hi` below with a `src` of "schema" was read
from vendor/llama.cpp/tools/server/server-schema.cpp (`set_limits(...)`), which
is the only authority on what the running child will accept. Where the schema
sets no bound, `hi` is a UI FENCE chosen here and marked `src="ui"` -- a fence
is a courtesy, not a claim about the engine.

LAW: no regex.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class Param:
    key: str
    label: str                 # plain-language name
    what: str                  # one sentence: what it does
    analogy: str               # the "think of it like" line
    lo: float | None = None
    hi: float | None = None
    src: str = "ui"            # "schema" = llama.cpp's own set_limits, "ui" = our fence
    step: float = 0.01
    integer: bool = False
    off_value: float | None = None   # the value that DISABLES it
    zero_breaks: bool = False        # True => 0 is catastrophic, never write it
    default: float | None = None
    group: str = "everyday"    # everyday | repetition | rare | startup
    try_this: str = ""
    restart: bool = False      # takes effect only when the child restarts

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# The sampler surface (per request)
# --------------------------------------------------------------------------
PARAMS: list[Param] = [
    Param("temperature", "Temperature",
          "How adventurous it is when choosing each next word.",
          "A cook following a recipe. Low, and they measure every gram exactly — "
          "the same dish every time. High, and they start improvising. Too high "
          "and dinner is a surprise nobody wanted.",
          lo=0.0, hi=4.0, src="schema-lo", step=0.05, off_value=None, default=0.8,
          group="everyday",
          try_this="0.2 for code and facts · 1.0 for conversation · 1.3 to brainstorm. "
                   "Past 2 it usually stops making sense — llama.cpp itself sets no "
                   "upper limit, the fence at 4 is ours."),
    Param("top_p", "Top P",
          "Keeps only the most likely words that together cover this much of its confidence.",
          "Taking the shortest shortlist that covers 95% of what it believes, and "
          "ignoring the long tail of unlikely words.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=1.0, zero_breaks=True,
          default=0.95, group="everyday",
          try_this="1.0 turns it off. Never 0 — nothing would survive the cut."),
    Param("top_k", "Top K",
          "Only ever consider its K best guesses for the next word.",
          "A shortlist of candidates. Twenty means it never looks past its twenty "
          "favourite options, however tempting the twenty-first.",
          lo=0, hi=200, src="schema-lo", step=1, integer=True, off_value=0,
          default=40, group="everyday",
          try_this="0 means no limit. 20–40 is normal."),
    Param("min_p", "Min P",
          "Drop any word far less likely than the favourite.",
          "A bar set relative to the leader: if the best word is 60% likely and "
          "min_p is 0.05, anything under 3% is out.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=0.0, default=0.05,
          group="everyday", try_this="0 turns it off. 0.05 is a good floor."),
    Param("max_tokens", "Longest reply",
          "The most words it may write before it has to stop.",
          "A word budget, not a target. It stops earlier when it has finished.",
          lo=1, hi=131072, src="ui", step=64, integer=True, default=8192,
          group="everyday",
          try_this="8,192 is about 6,000 words. A model that thinks first can "
                   "spend the whole budget thinking and say nothing."),
    Param("seed", "Seed",
          "Fixes the randomness so the same question gives the same answer.",
          "A recipe number. Reuse it and you cook the identical dish twice.",
          lo=-1, hi=None, src="ui", step=1, integer=True, default=-1,
          group="everyday", try_this="-1 is random each time. Any number repeats."),

    # ---- repetition -------------------------------------------------------
    Param("repeat_penalty", "Repeat penalty",
          "Makes words it has already used less attractive.",
          "A tax on saying the same thing twice.",
          lo=0.0, hi=2.0, src="ui", step=0.01, off_value=1.0, zero_breaks=True,
          default=1.0, group="repetition",
          try_this="1.0 is off. 1.1 is a gentle nudge. Below 1.0 it ENCOURAGES "
                   "repetition, and 0 breaks it outright."),
    Param("repeat_last_n", "How far back it looks",
          "How many recent words the repeat penalty considers.",
          "The length of its short-term memory for 'have I just said this?'",
          lo=-1, hi=8192, src="ui", step=16, integer=True, off_value=0, default=64,
          group="repetition", try_this="0 is off. -1 means the whole conversation."),
    Param("presence_penalty", "Penalise used words",
          "A flat charge on any word it has used before, however often.",
          "Used it once? It costs a little more from then on.",
          lo=-2.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. 0.5 encourages fresh vocabulary."),
    Param("frequency_penalty", "Penalise frequent words",
          "A charge that grows the more often a word has been used.",
          "The more you have said it, the more it costs to say again.",
          lo=-2.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. Good against 'very very very'."),
    Param("dry_multiplier", "Stop replaying phrases",
          "Penalises continuing any sequence that would recreate something it "
          "already wrote.",
          "Not just single words — it notices whole phrases coming round again.",
          lo=0.0, hi=5.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. 0.8 is sane for a model that loops."),
    Param("dry_base", "How fast that ramps",
          "How sharply the phrase penalty grows with the length of the repeat.",
          "A fine that doubles with every extra word you copy.",
          lo=1.0, hi=4.0, src="ui", step=0.05, off_value=None, zero_breaks=True,
          default=1.75, group="repetition",
          try_this="Must be at least 1.0 — llama.cpp replaces anything lower."),
    Param("dry_allowed_length", "Free repeat length",
          "Repeats shorter than this are not penalised at all.",
          "Short echoes like 'of the' are fine; whole clauses are not.",
          lo=0, hi=64, src="ui", step=1, integer=True, default=2, group="repetition"),
    Param("dry_penalty_last_n", "How far back it scans",
          "How much of the conversation is searched for repeated phrases.",
          "How long its memory is for phrases, as opposed to single words.",
          lo=-1, hi=None, src="schema", step=64, integer=True, off_value=0,
          default=-1, group="repetition", try_this="0 is off. -1 means everything."),

    # ---- rarely touched ---------------------------------------------------
    Param("typical_p", "Typical P",
          "Prefers words that are neither too obvious nor too surprising.",
          "Aiming for what a natural speaker would say — skipping both the "
          "boringly predictable and the bizarre.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=1.0, zero_breaks=True,
          default=1.0, group="rare", try_this="1.0 is off. Never 0."),
    Param("top_n_sigma", "Spread cutoff",
          "Keeps words whose scores sit within N standard deviations of the best.",
          "Judging the shortlist by how far behind the leader each option is, "
          "measured in spread rather than a fixed count.",
          lo=-1.0, hi=10.0, src="ui", step=0.1, off_value=-1.0, default=-1.0,
          group="rare", try_this="Below 0 is off. 1.5 is tight, 3 is loose."),
    Param("dynatemp_range", "Varying temperature",
          "Lets the temperature move up and down as it writes.",
          "A cook who improvises more when the recipe is vague and follows it "
          "exactly when it is precise.",
          lo=0.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="rare", try_this="0 keeps the temperature fixed."),
    Param("dynatemp_exponent", "Its curve",
          "How sharply the varying temperature reacts.",
          "Whether the cook changes their mind gradually or all at once.",
          lo=0.0, hi=4.0, src="ui", step=0.05, default=1.0, group="rare"),
    Param("xtc_probability", "Skip the obvious word",
          "Now and then, deliberately throw away the most predictable choice.",
          "Refusing to reach for the cliché, on purpose, some of the time.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=0.0, default=0.0,
          group="rare", try_this="0 is off. 0.5 for story writing, never for code."),
    Param("xtc_threshold", "How popular counts as obvious",
          "How likely a word must be before that skipping may apply to it.",
          "Where you draw the line between 'the expected word' and a real choice.",
          lo=0.0, hi=1.0, src="schema", step=0.01, default=0.1, group="rare",
          try_this="Above 0.5 disables the skipping entirely."),
    Param("min_keep", "Always keep at least",
          "Never let the filters cut the shortlist below this many words.",
          "A safety net so the strict settings above can never leave it with "
          "nothing to say.",
          lo=0, hi=100, src="ui", step=1, integer=True, off_value=0, default=0,
          group="rare"),
]

# --------------------------------------------------------------------------
# Startup settings -- these need the child restarted
# --------------------------------------------------------------------------
STARTUP: list[Param] = [
    Param("ctx", "How much it remembers",
          "The size of the conversation it can hold at once.",
          "The size of its desk. Everything it is working from has to fit on it.",
          lo=512, hi=1048576, src="ui", step=1024, integer=True, group="startup",
          restart=True,
          try_this="Bigger costs VRAM. The sizer shows what a size will really cost."),
    Param("gpu_layers", "How much runs on the card",
          "How many layers of the model live on the graphics card.",
          "Everything on the card is fast; anything left over runs on the "
          "processor and is far slower.",
          lo=0, hi=999, src="ui", step=1, integer=True, default=999,
          group="startup", restart=True),
    Param("reasoning_budget", "Thinking budget",
          "How many words it may spend thinking before it must answer.",
          "A timer on deliberation. When it runs out, it has to speak.",
          lo=-1, hi=131072, src="ui", step=64, integer=True, default=-1,
          group="startup", restart=True,
          try_this="-1 is unlimited. 0 ends thinking immediately."),
]

BY_KEY: dict[str, Param] = {p.key: p for p in PARAMS + STARTUP}


# --------------------------------------------------------------------------
# Clamping and the never-zero rule
# --------------------------------------------------------------------------
def clamp(key: str, value):
    """(value, note). Pull a value inside the real limits and say so when it moved.

    This is the server-side half of "make it to where you can't" -- the UI fences
    the slider, and this catches anything that arrives from a client anyway.
    """
    p = BY_KEY.get(key)
    if p is None or value is None:
        return value, ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value, ""
    note = ""
    if p.lo is not None and v < p.lo:
        note = f"{p.label} cannot go below {_fmt(p.lo)} — set to {_fmt(p.lo)}"
        v = p.lo
    if p.hi is not None and v > p.hi:
        note = f"{p.label} stops at {_fmt(p.hi)} — set to {_fmt(p.hi)}"
        v = p.hi
    if p.zero_breaks and v == 0:
        safe = p.off_value if p.off_value is not None else (p.default or 1.0)
        note = (f"{p.label} would break at 0 — using {_fmt(safe)}, which is what "
                "turns it off")
        v = safe
    return (int(v) if p.integer else v), note


def repair(params: dict, family_defaults: dict | None = None) -> tuple[dict, list[str]]:
    """Clamp everything, and replace a catastrophic zero with the family's value.

    His rule: never leave a broken zero and never leave a blank -- fill the
    closest viable value for the dominant family and SAY SO. `family_defaults`
    comes from brain.families.VENDOR_SAMPLING for the model's own family.
    """
    out, notes = {}, []
    fam = family_defaults or {}
    for k, v in (params or {}).items():
        p = BY_KEY.get(k)
        if p is not None and p.zero_breaks and _is_zero(v):
            if k in fam:
                out[k] = fam[k]
                notes.append(f"{p.label} arrived as 0, which breaks it — used "
                             f"{_fmt(fam[k])} from this model's family")
                continue
        nv, note = clamp(k, v)
        out[k] = nv
        if note:
            notes.append(note)
    return out, notes


def _is_zero(v) -> bool:
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


def _fmt(v) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else f"{f:g}"


def catalogue() -> dict:
    """Everything the console needs to draw and fence the controls."""
    return {
        "params": [p.to_dict() for p in PARAMS],
        "startup": [p.to_dict() for p in STARTUP],
        "groups": {
            "everyday": "The ones you'll actually use",
            "repetition": "When it repeats itself",
            "rare": "Rarely touched",
            "startup": "These need the model to restart",
        },
        "zero_is_off": sorted(p.key for p in PARAMS
                              if p.off_value == 0 and not p.zero_breaks),
        "zero_breaks": sorted(p.key for p in PARAMS if p.zero_breaks),
    }
