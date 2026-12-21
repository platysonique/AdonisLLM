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
    more: str = ""             # the deeper explanation behind "Learn more" (his order 2026-12-21)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# The sampler surface (per request)
# --------------------------------------------------------------------------
PARAMS: list[Param] = [
    Param("temperature", "Temperature",
          "How much chance it takes when it picks each next word. Low is careful and repeatable; high is loose and surprising.",
          "A cook following a recipe. Low, and they measure every gram exactly — "
          "the same dish every time. High, and they start improvising. Too high "
          "and dinner is a surprise nobody wanted.",
          lo=0.0, hi=4.0, src="schema-lo", step=0.05, off_value=None, default=0.8,
          group="everyday",
          try_this="0.2 for code and facts · 1.0 for conversation · 1.3 to brainstorm. "
                   "Past 2 it usually stops making sense — llama.cpp itself sets no "
                   "upper limit, the fence at 4 is ours.",
          more="At every step the model has a ranked list of possible next words, each with a likelihood. At 0 it always takes the top one, so the same question gets the same answer. As the number goes up, less likely words get picked more often: more variety, and more slips. About 0.2 to 0.7 suits code and facts, about 1 suits conversation, and past 2 answers usually fall apart. Top P, Top K and Min P trim that list before the pick is made, so they work together with this dial."),
    Param("top_p", "Top P",
          "Cuts the list of possible next words down to the most likely ones whose chances add up to this share. 1 keeps them all.",
          "Taking the shortest shortlist that covers 95% of what it believes, and "
          "ignoring the long tail of unlikely words.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=1.0, zero_breaks=True,
          default=0.95, group="everyday",
          try_this="1.0 turns it off. Never 0 — nothing would survive the cut.",
          more="At 0.8 the model lines its candidates up from most to least likely and keeps adding them until their chances total 80%. Everything after that point is thrown out for this word. Lower numbers make it stick to safe choices; 1 switches the cut off. 0 would leave nothing to choose from, so this dial refuses it."),
    Param("top_k", "Top K",
          "Only its K most likely next words are allowed. Everything below that rank is ignored. 0 means no limit.",
          "A shortlist of candidates. Twenty means it never looks past its twenty "
          "favourite options, however tempting the twenty-first.",
          lo=0, hi=200, src="schema-lo", step=1, integer=True, off_value=0,
          default=40, group="everyday",
          try_this="0 means no limit. 20–40 is normal.",
          more="At 20 the model may only choose among its 20 best candidates for each word, however close number 21 was. Small numbers (10 to 40) keep it focused; large numbers let rare words in. It works alongside Top P: whichever of the two cuts is tighter is the one that counts."),
    Param("min_p", "Min P",
          "Throws out any next word that is far less likely than the best one. 0 switches it off.",
          "A bar set relative to the leader: if the best word is 60% likely and "
          "min_p is 0.05, anything under 3% is out.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=0.0, default=0.05,
          group="everyday", try_this="0 turns it off. 0.05 is a good floor.",
          more="The number is a fraction of the favourite's chance. At 0.05 a word has to be at least 5% as likely as the top candidate to stay in. Unlike Top K it adapts by itself: when the model is sure, few words survive, and when it is unsure, many do. 0.05 to 0.1 is a common setting."),
    Param("max_tokens", "Longest reply",
          "The most it may write in one answer before it is cut off, counted in tokens (one token is about three quarters of a word).",
          "A word budget, not a target. It stops earlier when it has finished.",
          lo=1, hi=131072, src="ui", step=64, integer=True, default=8192,
          group="everyday",
          try_this="8,192 is about 6,000 words. A model that thinks first can "
                   "spend the whole budget thinking and say nothing.",
          more="This is a ceiling, not a target: a short answer stays short. On a model that thinks before it answers, the thinking counts toward this number too, so a number that is too low can end the answer before it has started. The reply also has to fit inside the context window together with the conversation so far."),
    Param("seed", "Seed",
          "The starting number for its dice. -1 gives a fresh roll every time; any other number repeats the same rolls.",
          "A recipe number. Reuse it and you cook the identical dish twice.",
          lo=-1, hi=None, src="ui", step=1, integer=True, default=-1,
          group="everyday", try_this="-1 is random each time. Any number repeats.",
          more="With the same seed, the same settings and the same conversation, the model gives the same answer again. That is useful for comparing two settings fairly, because the luck is taken out. It does not make answers better or worse."),

    # ---- repetition -------------------------------------------------------
    Param("repeat_penalty", "Repeat penalty",
          "Makes words it used recently less likely to be picked again. 1 switches it off.",
          "A tax on saying the same thing twice.",
          lo=0.0, hi=2.0, src="ui", step=0.01, off_value=1.0, zero_breaks=True,
          default=1.0, group="repetition",
          try_this="1.0 is off. 1.1 is a gentle nudge. Below 1.0 it ENCOURAGES "
                   "repetition, and 0 breaks it outright.",
          more="Above 1 it pushes recently used words down the list: 1.1 is a gentle push and 1.3 is a strong one that can make the writing strange, because ordinary words like 'the' get pushed down as well. Below 1 it does the opposite and encourages repeats. 0 would break the pick, so this dial refuses it. How far back 'recently' reaches is set by the next dial."),
    Param("repeat_last_n", "Repeat penalty: how far back",
          "How many of the most recent tokens the repeat penalties look at. 0 switches them off; -1 means the whole conversation.",
          "The length of its short-term memory for 'have I just said this?'",
          lo=-1, hi=8192, src="ui", step=16, integer=True, off_value=0, default=64,
          group="repetition", try_this="0 is off. -1 means the whole conversation.",
          more="At 64, only about the last 50 words count as recently used. A larger number catches repeats from further back, but it also punishes words that had a good reason to come back, such as a name."),
    Param("presence_penalty", "Used-word penalty",
          "Pushes down every word it has already used, by the same amount whether it was used once or twenty times. 0 switches it off.",
          "Used it once? It costs a little more from then on.",
          lo=-2.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. 0.5 encourages fresh vocabulary.",
          more="It nudges the model toward new words and new subjects. Positive numbers discourage going back over the same ground; negative numbers encourage it. Small values, 0.1 to 0.6, are the usual range."),
    Param("frequency_penalty", "Often-used-word penalty",
          "Pushes a word down more each time it has been used, so the tenth use costs more than the second. 0 switches it off.",
          "The more you have said it, the more it costs to say again.",
          lo=-2.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. Good against 'very very very'.",
          more="It helps with a model that keeps leaning on the same few words. Set too high, it starts avoiding ordinary words it really needs. Negative numbers do the reverse and make favourite words even more likely."),
    Param("dry_multiplier", "Stop replaying phrases",
          "Stops it repeating whole phrases it already wrote, by making the next word of an earlier run of words unlikely. 0 switches it off.",
          "Not just single words — it notices whole phrases coming round again.",
          lo=0.0, hi=5.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="repetition", try_this="0 is off. 0.8 is sane for a model that loops.",
          more="This is the rule known as DRY. It watches for the moment the model starts walking down a sentence it has already written, and makes the next step of that sentence unlikely. It leaves single repeated words alone, which is why it reads more naturally than Repeat penalty. 0.8 is a common strength. The three dials after it shape how it behaves."),
    Param("dry_base", "Phrase rule: how fast it grows",
          "How quickly the phrase penalty grows as the repeated run of words gets longer.",
          "A fine that doubles with every extra word you copy.",
          lo=1.0, hi=4.0, src="ui", step=0.05, off_value=None, zero_breaks=True,
          default=1.75, group="repetition",
          try_this="Must be at least 1.0 — llama.cpp replaces anything lower.",
          more="Each extra word of a repeat multiplies the penalty by this number, so long copies are punished far harder than short ones. 1.75 is the usual value. It only matters while Stop replaying phrases is above 0, and it cannot be 0."),
    Param("dry_allowed_length", "Phrase rule: free length",
          "Repeats up to this many words long are allowed with no penalty at all.",
          "Short echoes like 'of the' are fine; whole clauses are not.",
          lo=0, hi=64, src="ui", step=1, integer=True, default=2, group="repetition",
          more="At 2, a two-word echo such as 'of the' is free and the penalty starts with the third word. Raise it if the rule is breaking up names or set phrases that have to come back."),
    Param("dry_penalty_last_n", "Phrase rule: how far back",
          "How much of the conversation is searched for phrases it might be repeating. -1 means all of it; 0 switches the rule off.",
          "How long its memory is for phrases, as opposed to single words.",
          lo=-1, hi=None, src="schema", step=64, integer=True, off_value=0,
          default=-1, group="repetition", try_this="0 is off. -1 means everything.",
          more="A smaller number only catches repeats of recent text. It only matters while Stop replaying phrases is above 0."),

    # ---- rarely touched ---------------------------------------------------
    Param("typical_p", "Typical P",
          "Prefers words that are about as surprising as the model expected, and drops both the too-obvious and the too-odd. 1 switches it off.",
          "Aiming for what a natural speaker would say — skipping both the "
          "boringly predictable and the bizarre.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=1.0, zero_breaks=True,
          default=1.0, group="rare", try_this="1.0 is off. Never 0.",
          more="Most cuts only remove unlikely words. This one also removes words that are more predictable than the model's own average for that spot, which can make writing less flat. 0.9 to 0.95 is a light touch. 0 would leave nothing, so this dial refuses it."),
    Param("top_n_sigma", "Close-to-best cut",
          "Keeps only the words whose score is close to the best one. The number says how close. -1 switches it off.",
          "Judging the shortlist by how far behind the leader each option is, "
          "measured in spread rather than a fixed count.",
          lo=-1.0, hi=10.0, src="ui", step=0.1, off_value=-1.0, default=-1.0,
          group="rare", try_this="Below 0 is off. 1.5 is tight, 3 is loose.",
          more="The model gives every candidate a raw score. This rule measures how widely those scores are spread and keeps the words within this many spreads of the top score. 1 is a tight cut and 3 is a loose one. Its strength is that it keeps answers sensible even at a high temperature. Its usual name is Top N-sigma."),
    Param("dynatemp_range", "Varying temperature",
          "Lets the temperature rise and fall by up to this much from word to word, depending on how sure the model is. 0 switches it off.",
          "A cook who improvises more when the recipe is vague and follows it "
          "exactly when it is precise.",
          lo=0.0, hi=2.0, src="ui", step=0.05, off_value=0.0, default=0.0,
          group="rare", try_this="0 keeps the temperature fixed.",
          more="When the model is sure of the next word, the temperature drops; when many words look equally good, it rises. With Temperature at 0.7 and this dial at 0.3, the temperature moves between 0.4 and 1.0 as it writes."),
    Param("dynatemp_exponent", "Varying temperature: curve",
          "Shapes how the varying temperature responds. 1 is even; higher keeps it low until the model is really unsure.",
          "Whether the cook changes their mind gradually or all at once.",
          lo=0.0, hi=4.0, src="ui", step=0.05, default=1.0, group="rare",
          more="It only matters while Varying temperature is above 0."),
    Param("xtc_probability", "Skip the obvious word",
          "How often it deliberately throws away its top choices and takes a less expected word. 0 means never.",
          "Refusing to reach for the cliché, on purpose, some of the time.",
          lo=0.0, hi=1.0, src="schema", step=0.01, off_value=0.0, default=0.0,
          group="rare", try_this="0 is off. 0.5 for story writing, never for code.",
          more="This is the rule known as XTC, made for creative writing. On the share of words set here (0.5 is half of them), every candidate above the 'obvious' line is removed except the least likely one of them. It breaks up stock phrases. It hurts facts and code, where the obvious word is usually the right one."),
    Param("xtc_threshold", "Skip the obvious: what counts as obvious",
          "How likely a word has to be before the skip may remove it.",
          "Where you draw the line between 'the expected word' and a real choice.",
          lo=0.0, hi=1.0, src="schema", step=0.01, default=0.1, group="rare",
          try_this="Above 0.5 disables the skipping entirely.",
          more="At 0.1, any word with at least a 10% chance counts as obvious. It only matters while Skip the obvious word is above 0."),
    Param("min_keep", "Always keep at least",
          "However hard the other cuts trim the list, this many candidate words are always left. 0 sets no floor.",
          "A safety net so the strict settings above can never leave it with "
          "nothing to say.",
          lo=0, hi=100, src="ui", step=1, integer=True, off_value=0, default=0,
          group="rare",
          more="A safety net for aggressive settings: it stops the cuts from leaving the model a single choice. Most people never need it."),
]

# --------------------------------------------------------------------------
# Startup settings -- these need the child restarted
# --------------------------------------------------------------------------
STARTUP: list[Param] = [
    Param("ctx", "Context window",
          "How much text it can hold in view at once: the starter, the notes, the whole conversation and the answer it is writing, counted in tokens.",
          "The size of its desk. Everything it is working from has to fit on it.",
          lo=512, hi=1048576, src="ui", step=1024, integer=True, group="startup",
          restart=True,
          try_this="Bigger costs VRAM. The sizer shows what a size will really cost.",
          more="One token is about three quarters of a word, so 32,768 is roughly 25,000 words. When a conversation outgrows the window, its oldest part falls out of view. A bigger window needs more memory on the graphics card, and it is set when the model starts, so changing it means starting the model again. The model's file says how large a window it was trained for; going past that does not help."),
    Param("gpu_layers", "How much runs on the graphics card",
          "How many of the model's layers are put on the graphics card. Whatever is left runs on the processor, which is much slower.",
          "Everything on the card is fast; anything left over runs on the "
          "processor and is far slower.",
          lo=0, hi=999, src="ui", step=1, integer=True, default=999,
          group="startup", restart=True,
          more="999 means all of it. If the model does not fit in the card's memory, lowering this moves some layers to the processor so that it still runs, at a lower speed. It is set when the model starts."),
    Param("reasoning_budget", "Thinking budget",
          "How many tokens it may spend thinking before it has to start its answer. -1 is no limit; 0 is no thinking.",
          "A timer on deliberation. When it runs out, it has to speak.",
          lo=-1, hi=131072, src="ui", step=64, integer=True, default=-1,
          group="startup", restart=True,
          try_this="-1 is unlimited. 0 ends thinking immediately.",
          more="It only applies to models that think before they answer. A small budget gives faster, shallower answers; no limit lets a hard question get the thought it needs. It is set when the model starts."),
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
