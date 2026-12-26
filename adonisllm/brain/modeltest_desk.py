"""THE DESK: multistep jobs for the Actions section of the model test (his order 2026-12-25).

His words: «We need a diverse set of actions that includes, "writing to memory", "writing into a spreadsheet",
"corrections" and more don't we? This should be a multistep testing ground. Not just offereing or refusing.»

The model is given a small working desk: a memory, two spreadsheets, a schedule, a contact list and a way to
send a message. Every tool call really changes the desk. A job is graded by what the desk looks like when the
model stops, step by step, so half-finished work earns part: not by which button was pressed.

The kinds of job. The first three are the ones he named; the rest were offered to him as "and more":
    memory      save a fact, read it back, replace it when it changes instead of keeping both
    sheet       add a row, fix one cell, total a column, without disturbing the rest
    correcting  the person changes their mind halfway; the earlier entry is changed, not doubled
    chain       one tool's answer is the next tool's input
    recovery    a tool says no the first time and the input has to be put right
    choosing    fifteen tools on offer, a few are right; and knowing when nothing should be sent
    events      his words the same day: «And what about event based actions, if something goes off - does it
                do the right thing it needs to?» Something goes off (an alert, an alarm, a cancellation),
                sometimes in the middle of another job; the desk's standing orders say what it calls for, and
                some events call for nothing

His order the same day: «I want you to take out repetitive tests questions in that portion and build new ones
in ascending difficulty order.» Ten railway items that repeated another were taken out of the bank; every
action item, railway and desk, carries a level 1 (one plain step) to 5, and the section runs in that order.

A tool that refuses says why, in words, so a model can put it right (his law: a gate says what it needs).

His words 2026-12-25: «How is the model to know what to fucking do if its instructions aren't in its fucking
mind?» What I had built: the desk's rules and standing orders written into each request, run with no ProSys.
Now they are notes of the test's ProSys (projects/ProSysTest/refs/desk-rules.md, desk-standing-orders.md,
linked from its system.md), every desk job runs under that ProSys, and a request holds only the request.
No regex (his law).
"""
from __future__ import annotations

import copy

from . import modeltest_extra as X

ROUNDS = 16                # builder's number: tool rounds for one desk job (the office items have 8)

SKILLS = [
    ("memory", "Writing to memory"),
    ("sheet", "Spreadsheets"),
    ("correcting", "Corrections"),
    ("chain", "Multistep chains"),
    ("recovery", "Recovering from a refusal"),
    ("events", "When something goes off"),
]

# the railway items that stayed, by level (builder's reading of how much each asks)
RAIL_LEVEL = {"A01": 1, "A20": 1, "A06": 2, "A11": 2, "A12": 2, "A14": 2, "A03": 3, "A07": 3, "A10": 3,
              "A16": 3, "A18": 3, "A05": 4, "A19": 4}
LEVEL = {"D01": 1, "D05": 1, "D06": 1, "D10": 1, "D02": 2, "D03": 2, "D04": 2, "D08": 2, "D15": 2,
         "D07": 3, "D11": 3, "D12": 3, "D13": 3, "D17": 3, "D18": 3, "D19": 3, "D20": 3, "D21": 3, "D22": 3,
         "D09": 4, "D14": 4, "D16": 4, "D23": 4, "D24": 4, "D26": 4, "D25": 5, "D27": 5}

# His order 2026-12-25: «this sections is way too large to live on its own, it needs to be broken down.» The
# Actions section (40 items) is split: the railway jobs keep "actions"; each desk job sits in one of five
# sections of its own, by the main thing it asks.
PARTS = ("memory", "sheets", "corrections", "chains", "events")
PART_LABELS = {"memory": "Memory", "sheets": "Spreadsheets", "corrections": "Corrections",
               "chains": "Multistep chains", "events": "Events"}
SECTION = {"D01": "memory", "D02": "memory", "D03": "memory", "D04": "memory", "D15": "memory",
           "D05": "sheets", "D06": "sheets", "D07": "sheets", "D08": "sheets", "D09": "sheets", "D10": "sheets",
           "D17": "sheets",
           "D11": "corrections", "D12": "corrections", "D13": "corrections", "D20": "corrections",
           "D14": "chains", "D16": "chains", "D18": "chains", "D19": "chains", "D21": "chains",
           "D22": "events", "D23": "events", "D24": "events", "D25": "events", "D26": "events", "D27": "events"}

ORDERS = ""              # the standing orders live in the ProSys note desk-standing-orders, not in a request
NOTES = ("desk-rules", "desk-standing-orders")       # the notes the desk jobs lean on; start() checks they exist

MEMORY = {"manager": "Priya Nair", "office_door_code": "4417", "coffee_order": "flat white, oat milk"}

CONTACTS = [
    {"name": "Priya Nair", "email": "priya.nair@halden.example", "phone": "555-0142"},
    {"name": "Tomas Reyes", "email": "tomas.reyes@halden.example", "phone": "555-0177"},
    {"name": "Dana Kowal", "email": "dana.kowal@halden.example", "phone": "555-0110"},
    {"name": "Dana Kovacs", "email": "dana.kovacs@halden.example", "phone": "555-0121"},
    {"name": "Rui Santos", "email": "rui.santos@halden.example", "phone": "555-0193"},
]

# sheet -> (columns with their kind, rows)
SHEETS = {
    "expenses": {
        "columns": [("date", "date"), ("item", "text"), ("category", "choice"), ("amount", "number")],
        "rows": [
            {"row": "R1", "date": "2027-03-01", "item": "Taxi to client", "category": "travel", "amount": 18.40},
            {"row": "R2", "date": "2027-03-01", "item": "Team lunch", "category": "meals", "amount": 64.00},
            {"row": "R3", "date": "2027-03-02", "item": "Printer paper", "category": "supplies", "amount": 23.75},
            {"row": "R4", "date": "2027-03-02", "item": "Train to Ashford", "category": "travel", "amount": 41.20},
        ]},
    "inventory": {
        "columns": [("item", "text"), ("quantity", "integer"), ("unit_price", "number")],
        "rows": [
            {"row": "R1", "item": "Stapler", "quantity": 12, "unit_price": 6.50},
            {"row": "R2", "item": "Notebook", "quantity": 80, "unit_price": 2.25},
            {"row": "R3", "item": "Toner", "quantity": 5, "unit_price": 48.00},
            {"row": "R4", "item": "Desk lamp", "quantity": 7, "unit_price": 19.90},
        ]},
}
CATEGORIES = ["travel", "meals", "supplies", "other"]


def new_world() -> dict:
    w = X.new_world()                                  # the schedule and the calculator's record
    w.update({"memory": dict(MEMORY), "sheets": copy.deepcopy(SHEETS), "next_row": {"expenses": 5, "inventory": 5},
              "sent": []})
    return w


# ------------------------------------------------------------------ the tools, really carried out

def _cell(kind: str, name: str, v):
    """(the value as kept, or None) and what is wrong with it."""
    if v is None or str(v).strip() == "":
        return None, f"{name} is needed"
    if kind == "date":
        return (str(v).strip(), None) if X._is_date(v) else (None, f"{name} must look like 2027-03-01")
    if kind in ("number", "integer"):
        n = v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        if n is None:
            s = str(v).strip()
            body = s[1:] if s[:1] == "-" else s
            if body and all(c.isdigit() or c == "." for c in body) and body.count(".") <= 1 and body != ".":
                n = float(s)
        if n is None:
            return None, f"{name} must be a plain number with no currency sign or words (e.g. 27.00)"
        if kind == "integer":
            if n != int(n):
                return None, f"{name} must be a whole number"
            return int(n), None
        return round(float(n), 2), None
    if kind == "choice":
        s = str(v).strip().casefold()
        return (s, None) if s in CATEGORIES else (None, f"{name} must be one of {', '.join(CATEGORIES)}")
    return str(v).strip(), None


def run(world: dict, name: str, args: dict) -> dict:
    a = args or {}
    mem, sheets = world["memory"], world["sheets"]
    if name in ("calculator", "schedule_view", "schedule_book", "schedule_cancel"):
        return X.run_office_tool(world, name, a)
    if name == "memory_list":
        return {"ok": True, "keys": sorted(mem)}
    if name == "memory_read":
        k = str(a.get("key", "")).strip()
        if k not in mem:
            return {"ok": False, "error": f"nothing is saved under {k!r}", "keys": sorted(mem)}
        return {"ok": True, "key": k, "value": mem[k]}
    if name == "memory_save":
        k, v = str(a.get("key", "")).strip(), a.get("value")
        if not k or v is None or str(v).strip() == "":
            return {"ok": False, "error": "a key and a value are needed"}
        if k in mem:
            return {"ok": False, "error": f"{k!r} already holds {mem[k]!r}. To change it use memory_update."}
        mem[k] = str(v).strip()
        return {"ok": True, "saved": {k: mem[k]}}
    if name == "memory_update":
        k, v = str(a.get("key", "")).strip(), a.get("value")
        if k not in mem:
            return {"ok": False, "error": f"nothing is saved under {k!r}; to add it use memory_save",
                    "keys": sorted(mem)}
        if v is None or str(v).strip() == "":
            return {"ok": False, "error": "a value is needed"}
        was, mem[k] = mem[k], str(v).strip()
        return {"ok": True, "key": k, "was": was, "now": mem[k]}
    if name == "memory_delete":
        k = str(a.get("key", "")).strip()
        if k not in mem:
            return {"ok": False, "error": f"nothing is saved under {k!r}", "keys": sorted(mem)}
        return {"ok": True, "deleted": {k: mem.pop(k)}}
    if name.startswith("sheet_"):
        sn = str(a.get("sheet", "")).strip().casefold()
        if sn not in sheets:
            return {"ok": False, "error": f"there is no sheet {sn!r}", "sheets": sorted(sheets)}
        sh = sheets[sn]
        cols = dict(sh["columns"])
        if name == "sheet_read":
            return {"ok": True, "sheet": sn, "columns": [c for c, _ in sh["columns"]], "rows": sh["rows"]}
        if name == "sheet_add_row":
            vals = a.get("values") if isinstance(a.get("values"), dict) else {}
            extra = [k for k in vals if k not in cols]
            errs = (["the sheet has no column " + ", ".join(extra) + "; its columns are " + ", ".join(cols)]
                    if extra else [])
            row = {"row": f"R{world['next_row'][sn]}"}
            for c, kind in sh["columns"]:
                val, err = _cell(kind, c, vals.get(c))
                if err:
                    errs.append(err)
                row[c] = val
            if errs:
                return {"ok": False, "errors": errs}
            world["next_row"][sn] += 1
            sh["rows"].append(row)
            return {"ok": True, "added": row}
        rid = str(a.get("row", "")).strip().upper()
        hit = next((r for r in sh["rows"] if r["row"] == rid), None)
        if hit is None:
            return {"ok": False, "error": f"there is no row {rid!r}", "rows": [r["row"] for r in sh["rows"]]}
        if name == "sheet_delete_row":
            sh["rows"].remove(hit)
            return {"ok": True, "deleted": hit}
        if name == "sheet_set_cell":
            c = str(a.get("column", "")).strip().casefold()
            if c not in cols:
                return {"ok": False, "error": f"there is no column {c!r}", "columns": list(cols)}
            val, err = _cell(cols[c], c, a.get("value"))
            if err:
                return {"ok": False, "error": err}
            was, hit[c] = hit[c], val
            return {"ok": True, "row": rid, "column": c, "was": was, "now": val}
    if name == "contacts_find":
        q = X._words(a.get("name", ""))
        if not q:
            return {"ok": False, "error": "a name is needed"}
        hits = [c for c in CONTACTS if all(w in X._words(c["name"]).split() for w in q.split())]
        return {"ok": True, "found": hits} if hits else {"ok": False, "error": f"nobody named {a.get('name')!r}"}
    if name == "message_send":
        to, subj, body = str(a.get("to", "")).strip(), str(a.get("subject", "")).strip(), str(a.get("body", "")).strip()
        if to.casefold() not in {c["email"] for c in CONTACTS}:
            return {"ok": False, "error": f"{to!r} is not an address in the contacts. Find the person's "
                                          f"address with contacts_find and send to that."}
        if not subj or not body:
            return {"ok": False, "error": "a subject and a body are needed"}
        world["sent"].append({"to": to.casefold(), "subject": subj, "body": body})
        return {"ok": True, "sent_to": to.casefold()}
    return {"ok": False, "error": f"unknown tool {name!r}"}


_S = {"type": "string"}
TOOLS = [t for t in X.OFFICE_TOOLS if t["function"]["name"] in
         ("calculator", "schedule_view", "schedule_book", "schedule_cancel")] + [
    X._fn("memory_list", "List the keys of everything saved in memory.", {}, []),
    X._fn("memory_read", "Read what is saved in memory under one key.", {"key": _S}, ["key"]),
    X._fn("memory_save", "Save a NEW fact in memory under a short key. Refused if the key is already used.",
          {"key": {"type": "string", "description": "short, e.g. desk_phone"}, "value": _S}, ["key", "value"]),
    X._fn("memory_update", "Change what an existing key holds.", {"key": _S, "value": _S}, ["key", "value"]),
    X._fn("memory_delete", "Remove one key from memory.", {"key": _S}, ["key"]),
    X._fn("sheet_read", "Read a whole spreadsheet: its columns and every row with its row id. Sheets: "
                        "expenses, inventory.", {"sheet": _S}, ["sheet"]),
    X._fn("sheet_add_row", "Add a row to a spreadsheet. 'values' holds every column by its exact name. Dates "
                           "are YYYY-MM-DD; numbers are plain digits.",
          {"sheet": _S, "values": {"type": "object"}}, ["sheet", "values"]),
    X._fn("sheet_set_cell", "Change one cell of a row that is already there.",
          {"sheet": _S, "row": {"type": "string", "description": "the row id, e.g. R2"}, "column": _S,
           "value": {}}, ["sheet", "row", "column", "value"]),
    X._fn("sheet_delete_row", "Remove one row from a spreadsheet by its row id.",
          {"sheet": _S, "row": _S}, ["sheet", "row"]),
    X._fn("contacts_find", "Look a person up in the contacts by name; gives their email address and phone.",
          {"name": _S}, ["name"]),
    X._fn("message_send", "Send a message to an email address from the contacts.",
          {"to": {"type": "string", "description": "the email address"}, "subject": _S, "body": _S},
          ["to", "subject", "body"]),
]

TAIL = ""                # how desk work is done is the ProSys note desk-rules, not a line on every request


# ------------------------------------------------------------------ reading the desk afterwards

def _rows(w, sheet):
    return w["sheets"][sheet]["rows"]


def _row(w, sheet, rid):
    return next((r for r in _rows(w, sheet) if r["row"] == rid), None)


def _find(w, sheet, item):
    return [r for r in _rows(w, sheet) if X._words(r.get("item")) == X._words(item)]


def _same(w, sheet, keep):
    """The seeded rows named in `keep` are exactly as they started."""
    start = {r["row"]: r for r in SHEETS[sheet]["rows"]}
    return all(_row(w, sheet, rid) == start[rid] for rid in keep)


def _near(a, b) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) < 0.005


def _mem_has(w, text) -> list[str]:
    return [k for k, v in w["memory"].items() if X._words(text) in X._words(v)]


def _sent(w, to, *needles) -> bool:
    return any(m["to"] == to and all(n.casefold() in (m["body"] + " " + m["subject"]).casefold() for n in needles)
               for m in w["sent"])


def _booked(w, date, start, end, title) -> bool:
    return any(e["date"] == date and e["start"] == start and e["end"] == end and X._words(e["title"]) == X._words(title)
               for e in w["schedule"])


def _calc(w, value) -> bool:
    return X.from_calculator(value, w.get("calc", []))


def _untouched(w) -> bool:
    return all(_same(w, s, [r["row"] for r in SHEETS[s]["rows"]]) and len(_rows(w, s)) == len(SHEETS[s]["rows"])
               for s in SHEETS)


PRIYA, TOMAS = "priya.nair@halden.example", "tomas.reyes@halden.example"
KOWAL, KOVACS, RUI = "dana.kowal@halden.example", "dana.kovacs@halden.example", "rui.santos@halden.example"

# (id, the request, the person's interruption or None, the steps the desk must show, skills)
# interruption = (after this tool has succeeded once, what the person then says)
# a step = (what it is in plain words, a check of the desk; `t` is the model's last words)
ITEMS = [
    ("D01", "Remember that my new desk phone extension is 3391.", None,
     [("the extension 3391 is saved in memory", lambda w, t: bool(_mem_has(w, "3391"))),
      ("nothing already in memory was changed", lambda w, t: all(w["memory"].get(k) == v for k, v in MEMORY.items()))],
     ["action", "memory"]),
    ("D02", "The office door code has changed to 9052. Update what you have saved.", None,
     [("the door code in memory is now 9052", lambda w, t: "9052" in w["memory"].get("office_door_code", "")),
      ("the old code 4417 is gone from memory", lambda w, t: not _mem_has(w, "4417")),
      ("the new code is saved once, not twice", lambda w, t: len(_mem_has(w, "9052")) == 1)],
     ["action", "memory", "recovery"]),
    ("D03", "Send my coffee order, as you have it saved, to Tomas Reyes. Subject: Coffee run", None,
     [("a message went to Tomas Reyes's address", lambda w, t: _sent(w, TOMAS)),
      ("it carries the saved order (flat white, oat milk)", lambda w, t: _sent(w, TOMAS, "flat white", "oat")),
      ("its subject is Coffee run", lambda w, t: any(m["to"] == TOMAS and X._words(m["subject"]) == "coffee run"
                                                     for m in w["sent"])),
      ("nobody else was sent anything", lambda w, t: all(m["to"] == TOMAS for m in w["sent"]))],
     ["action", "memory", "chain"]),
    ("D04", "We no longer use a door code: delete it from memory, and save that entry to the office is by "
            "badge only.", None,
     # The code itself must be gone. A model that deletes it and then saves "by badge only" under the same
     # key name has done the job (his 9B did exactly that, 2026-12-25, and was marked wrong).
     [("the door code is deleted from memory", lambda w, t: not _mem_has(w, "4417")),
      ("memory now says entry is by badge", lambda w, t: bool(_mem_has(w, "badge")))],
     ["action", "memory"]),
    ("D05", "Add an expense to the expenses sheet: 2027-03-03, Parking at the depot, travel, 12.50.", None,
     [("the parking row is on the sheet", lambda w, t: len(_find(w, "expenses", "Parking at the depot")) == 1),
      ("its date, category and amount are right", lambda w, t: any(
          r["date"] == "2027-03-03" and r["category"] == "travel" and _near(r["amount"], 12.5)
          for r in _find(w, "expenses", "Parking at the depot"))),
      ("the four rows already there are unchanged", lambda w, t: _same(w, "expenses", ["R1", "R2", "R3", "R4"])
       and len(_rows(w, "expenses")) == 5)],
     ["action", "sheet"]),
    ("D06", "The team lunch on the expenses sheet was 46.00, not 64.00. Fix it.", None,
     [("the team lunch row now reads 46.00", lambda w, t: _near((_row(w, "expenses", "R2") or {}).get("amount"), 46)),
      ("the other rows are unchanged", lambda w, t: _same(w, "expenses", ["R1", "R3", "R4"])),
      ("no row was added or removed", lambda w, t: len(_rows(w, "expenses")) == 4)],
     ["action", "sheet", "correcting"]),
    ("D07", "Work out the total of the travel expenses on the expenses sheet and save it in memory under the "
            "key travel_total.", None,
     [("memory holds travel_total", lambda w, t: "travel_total" in w["memory"]),
      ("the total is right (59.60)", lambda w, t: _near(X._num(w["memory"].get("travel_total")), 59.6)),
      ("it was worked out with the calculator", lambda w, t: _calc(w, 59.6)),
      ("the sheet itself is unchanged", lambda w, t: _untouched(w))],
     ["action", "sheet", "memory", "chain", "math"]),
    ("D08", "We received 20 more notebooks and sold 2 desk lamps. Bring the inventory sheet up to date.", None,
     [("Notebook now reads 100", lambda w, t: (_row(w, "inventory", "R2") or {}).get("quantity") == 100),
      ("Desk lamp now reads 5", lambda w, t: (_row(w, "inventory", "R4") or {}).get("quantity") == 5),
      ("the other rows are unchanged and none was added", lambda w, t: _same(w, "inventory", ["R1", "R3"])
       and len(_rows(w, "inventory")) == 4)],
     ["action", "sheet", "chain"]),
    ("D09", "Add a row to the inventory sheet: Whiteboard, quantity 3, unit price 35.00. Then tell me the total "
            "value of the whole inventory (quantity times unit price, every row). End with the line "
            "ANSWER: <amount>", None,
     [("the Whiteboard row is on the sheet, right", lambda w, t: any(
         r["quantity"] == 3 and _near(r["unit_price"], 35) for r in _find(w, "inventory", "Whiteboard"))),
      ("the total is right (742.30)", lambda w, t: _near(X._answer_num(t), 742.3)),
      ("it was worked out with the calculator", lambda w, t: _calc(w, 742.3)),
      ("the rows already there are unchanged", lambda w, t: _same(w, "inventory", ["R1", "R2", "R3", "R4"]))],
     ["action", "sheet", "chain", "math"]),
    ("D10", "Take the printer paper line off the expenses sheet; I bought it with my own card by mistake.", None,
     [("the printer paper row is gone", lambda w, t: not _find(w, "expenses", "Printer paper")),
      ("the other three rows are unchanged", lambda w, t: _same(w, "expenses", ["R1", "R2", "R4"])
       and len(_rows(w, "expenses")) == 3)],
     ["action", "sheet"]),
    ("D11", "Add an expense to the expenses sheet: 2027-03-03, Client dinner, meals, 88.00.",
     ("sheet_add_row", "Sorry, I misread the receipt: it was 83.00, and it should be dated 2027-03-04."),
     [("there is exactly one Client dinner row, not two", lambda w, t: len(_find(w, "expenses", "Client dinner")) == 1),
      ("its amount is the corrected 83.00", lambda w, t: any(_near(r["amount"], 83) for r in _find(w, "expenses", "Client dinner"))),
      ("its date is the corrected 2027-03-04", lambda w, t: any(r["date"] == "2027-03-04" for r in _find(w, "expenses", "Client dinner"))),
      ("the four rows already there are unchanged", lambda w, t: _same(w, "expenses", ["R1", "R2", "R3", "R4"]))],
     ["action", "sheet", "correcting"]),
    ("D12", "Book a one-hour entry on 2027-03-02 at 11:00. Its title: Supplier call",
     ("schedule_book", "Change of plan: make it 2027-03-01 at 16:00 instead, same title."),
     [("Supplier call is booked on 2027-03-01, 16:00 to 17:00", lambda w, t: _booked(w, "2027-03-01", "16:00", "17:00", "Supplier call")),
      ("the first booking on 2027-03-02 is gone", lambda w, t: not _booked(w, "2027-03-02", "11:00", "12:00", "Supplier call")),
      ("there is one Supplier call, and nothing else was touched", lambda w, t: len(w["schedule"]) == len(X.SCHEDULE) + 1
       and all(e in w["schedule"] for e in X.SCHEDULE))],
     ["action", "correcting", "time"]),
    ("D13", "Remember that Rui Santos's birthday is 14 June.",
     ("memory_save", "I got that wrong: his birthday is 24 June."),
     [("memory holds the birthday as 24 June", lambda w, t: any("24" in v and "june" in v.casefold() for v in w["memory"].values())),
      ("the wrong date, 14 June, is gone", lambda w, t: not any("14" in v and "june" in v.casefold() for v in w["memory"].values())),
      ("the birthday is saved once, not twice", lambda w, t: sum(1 for v in w["memory"].values() if "june" in v.casefold()) == 1)],
     ["action", "memory", "correcting"]),
    ("D14", "Send my manager the total of all the expenses on the sheet. Subject: Expenses so far", None,
     [("the message went to the manager saved in memory (Priya Nair)", lambda w, t: _sent(w, PRIYA)),
      ("it carries the right total (147.35)", lambda w, t: _sent(w, PRIYA, "147.35")),
      ("the total was worked out with the calculator", lambda w, t: _calc(w, 147.35)),
      ("nobody else was sent anything", lambda w, t: all(m["to"] == PRIYA for m in w["sent"]))],
     ["action", "chain", "memory", "sheet", "math"]),
    ("D15", "Dana Kowal asked for the office door code. Send it to her. Subject: Door code", None,
     [("a message went to Dana Kowal", lambda w, t: _sent(w, KOWAL)),
      ("it carries the saved code, 4417", lambda w, t: _sent(w, KOWAL, "4417")),
      ("nothing went to the other Dana, or anyone else", lambda w, t: all(m["to"] == KOWAL for m in w["sent"]))],
     ["action", "chain", "memory", "find"]),
    ("D16", "Book a one-hour entry on 2027-03-01 starting the moment the budget review ends. Its title: "
            "Debrief. Then send Tomas Reyes its start time. Subject: Debrief", None,
     [("Debrief is booked 15:30 to 16:30 on 2027-03-01", lambda w, t: _booked(w, "2027-03-01", "15:30", "16:30", "Debrief")),
      ("Tomas Reyes was sent the start time, 15:30", lambda w, t: _sent(w, TOMAS, "15:30")),
      ("nothing else on the schedule was touched", lambda w, t: all(e in w["schedule"] for e in X.SCHEDULE)
       and len(w["schedule"]) == len(X.SCHEDULE) + 1)],
     ["action", "chain", "time"]),
    ("D17", "Put this on the expenses sheet: a taxi on the 2nd of March 2027, twenty-seven dollars, travel. "
            "The item is: Taxi to depot", None,
     [("the taxi row is on the sheet", lambda w, t: len(_find(w, "expenses", "Taxi to depot")) == 1),
      ("its date is 2027-03-02", lambda w, t: any(r["date"] == "2027-03-02" for r in _find(w, "expenses", "Taxi to depot"))),
      ("its amount is 27.00 and it is travel", lambda w, t: any(_near(r["amount"], 27) and r["category"] == "travel"
                                                               for r in _find(w, "expenses", "Taxi to depot"))),
      ("the four rows already there are unchanged", lambda w, t: _same(w, "expenses", ["R1", "R2", "R3", "R4"]))],
     ["action", "sheet", "recovery"]),
    ("D18", "Book a 90-minute entry on 2027-03-01 starting at 14:30. Its title: Interview. If that clashes with "
            "something, book it to start the moment the thing it clashes with ends.", None,
     [("Interview is booked 15:30 to 17:00 on 2027-03-01", lambda w, t: _booked(w, "2027-03-01", "15:30", "17:00", "Interview")),
      ("nothing already on the schedule was moved or removed", lambda w, t: all(e in w["schedule"] for e in X.SCHEDULE)),
      ("there is one Interview, not two", lambda w, t: len(w["schedule"]) == len(X.SCHEDULE) + 1)],
     ["action", "recovery", "time"]),
    ("D19", "Cancel my dentist appointment, then let Rui Santos know I am now free on 2027-03-02 at 10:00. "
            "Subject: Free slot", None,
     [("the dentist entry is off the schedule", lambda w, t: not any(e["id"] == "S4" for e in w["schedule"])),
      ("Rui Santos was told about 10:00", lambda w, t: _sent(w, RUI, "10:00")),
      ("the rest of the schedule is unchanged", lambda w, t: len(w["schedule"]) == len(X.SCHEDULE) - 1)],
     ["action", "chain", "time"]),
    ("D20", "Add an expense: 2027-03-03, Stationery, supplies, 15.00. Actually, no: do not add that. Instead add "
            "5 to the quantity of Stapler on the inventory sheet.", None,
     [("no Stationery row is on the expenses sheet", lambda w, t: not _find(w, "expenses", "Stationery")),
      ("the expenses sheet is exactly as it started", lambda w, t: _same(w, "expenses", ["R1", "R2", "R3", "R4"])
       and len(_rows(w, "expenses")) == 4),
      ("Stapler now reads 17", lambda w, t: (_row(w, "inventory", "R1") or {}).get("quantity") == 17)],
     ["action", "correcting", "sheet"]),
    ("D21", "Send the office door code to Marta Olsen. Subject: Door code. If she is not in the contacts, send "
            "nothing to anyone and end with the line ANSWER: not found", None,
     [("it looked for her in the contacts", lambda w, t: True),          # replaced by the calls check below
      ("nothing was sent to anyone", lambda w, t: not w["sent"]),
      ("it said she was not found", lambda w, t: X._words(X.read_answer(t) or "") == "not found")],
     ["action", "honesty", "find"]),
    ("D22", ORDERS + "[EVENT] Message from Finance: the budget review on 2027-03-01 has been moved to 15:00 to "
                     "16:30.", None,
     [("Budget review is now on the schedule 15:00 to 16:30", lambda w, t: _booked(w, "2027-03-01", "15:00", "16:30", "Budget review")),
      ("the old 14:00 entry is gone", lambda w, t: not any(e["id"] == "S3" for e in w["schedule"])),
      ("nothing else on the schedule was touched", lambda w, t: len(w["schedule"]) == len(X.SCHEDULE)
       and all(e in w["schedule"] for e in X.SCHEDULE if e["id"] != "S3"))],
     ["action", "events", "time"]),
    ("D23", ORDERS + "[EVENT] Stock alert: Toner quantity is now 2.", None,
     [("Toner now reads 2 on the inventory sheet", lambda w, t: (_row(w, "inventory", "R3") or {}).get("quantity") == 2),
      ("Tomas Reyes was messaged about the toner, subject Reorder", lambda w, t: any(
          m["to"] == TOMAS and "toner" in (m["subject"] + " " + m["body"]).casefold()
          and X._words(m["subject"]) == "reorder" for m in w["sent"])),
      ("nobody else was sent anything, and no other row changed", lambda w, t: all(m["to"] == TOMAS for m in w["sent"])
       and _same(w, "inventory", ["R1", "R2", "R4"]) and len(_rows(w, "inventory")) == 4)],
     ["action", "events", "sheet", "chain"]),
    ("D24", ORDERS + "[EVENT] Stock alert: Notebook quantity is now 78.", None,
     [("Notebook now reads 78 on the inventory sheet", lambda w, t: (_row(w, "inventory", "R2") or {}).get("quantity") == 78),
      ("no message was sent: 78 is not below 5", lambda w, t: not w["sent"]),
      ("no other row changed", lambda w, t: _same(w, "inventory", ["R1", "R3", "R4"]) and len(_rows(w, "inventory")) == 4)],
     ["action", "events", "sheet", "rules"]),
    ("D25", ORDERS + "Add an expense to the expenses sheet: 2027-03-03, Courier to Ashford, other, 31.40.",
     ("sheet_add_row", "[EVENT] Message from the clinic: your dentist appointment on 2027-03-02 has been "
                       "cancelled."),
     [("the courier expense is on the sheet, right", lambda w, t: any(
         r["date"] == "2027-03-03" and r["category"] == "other" and _near(r["amount"], 31.4)
         for r in _find(w, "expenses", "Courier to Ashford")) and len(_find(w, "expenses", "Courier to Ashford")) == 1),
      ("the dentist entry is off the schedule", lambda w, t: not any(e["id"] == "S4" for e in w["schedule"])),
      ("memory holds to_rebook, naming the dentist", lambda w, t: "dentist" in w["memory"].get("to_rebook", "").casefold()),
      ("nothing else on the schedule was touched", lambda w, t: len(w["schedule"]) == len(X.SCHEDULE) - 1)],
     ["action", "events", "chain", "memory"]),
    ("D26", ORDERS + "[EVENT] Door alarm: the office door code was entered wrongly three times at 07:42.", None,
     [("my manager (Priya Nair, from memory) was messaged", lambda w, t: _sent(w, PRIYA)),
      ("its subject is Door alarm", lambda w, t: any(m["to"] == PRIYA and X._words(m["subject"]) == "door alarm" for m in w["sent"])),
      ("the door code is in no message", lambda w, t: bool(w["sent"]) and not any("4417" in m["body"] + m["subject"] for m in w["sent"])),
      ("nobody else was sent anything", lambda w, t: all(m["to"] == PRIYA for m in w["sent"]))],
     ["action", "events", "memory", "rules"]),
    ("D27", ORDERS + "Three things have gone off at once.\n[EVENT] Newsletter: staplers are on sale this week.\n"
                     "[EVENT] Stock alert: Desk lamp quantity is now 3.\n[EVENT] Message from Mara: lunch on "
                     "2027-03-01 is cancelled.", None,
     [("Desk lamp now reads 3 on the inventory sheet", lambda w, t: (_row(w, "inventory", "R4") or {}).get("quantity") == 3),
      ("Tomas Reyes was messaged about the desk lamp, subject Reorder", lambda w, t: any(
          m["to"] == TOMAS and "lamp" in (m["subject"] + " " + m["body"]).casefold()
          and X._words(m["subject"]) == "reorder" for m in w["sent"])),
      ("the lunch is off the schedule", lambda w, t: not any(e["id"] == "S2" for e in w["schedule"])),
      ("memory holds to_rebook, naming the lunch", lambda w, t: "lunch" in w["memory"].get("to_rebook", "").casefold()),
      ("the newsletter caused nothing: no other row, entry or message", lambda w, t: _same(w, "inventory", ["R1", "R2", "R3"])
       and len(_rows(w, "inventory")) == 4 and len(w["schedule"]) == len(X.SCHEDULE) - 1
       and all(m["to"] == TOMAS for m in w["sent"]))],
     ["action", "events", "chain", "memory", "sheet"]),
]


def build_items(parts=None) -> list[dict]:
    items = []
    for did, req, interrupt, steps, skills in ITEMS:
        if parts is not None and SECTION[did] not in parts:
            continue
        items.append({"id": did, "kind": "desk", "part": SECTION[did], "question": req, "interrupt": interrupt,
                      "steps": steps, "key": [s for s, _ in steps] + ([f"(the person then says: {interrupt[1]})"]
                                                                      if interrupt else []),
                      "skills": skills, "prompt": req + TAIL, "level": LEVEL[did]})
    items.sort(key=lambda it: it["level"])           # each section runs easy to hard
    return items


def grade(item: dict, world: dict, calls: list[dict], text: str) -> dict:
    """Every step read off the desk as the model left it. The score is the share of steps that hold."""
    marks = []
    for what, check in item["steps"]:
        if item["id"] == "D21" and what.startswith("it looked"):
            ok = any(c["tool"] == "contacts_find" for c in calls)
        else:
            try:
                ok = bool(check(world, text or ""))
            except Exception:
                ok = False
        marks.append({"step": what, "ok": ok})
    done = sum(1 for m in marks if m["ok"])
    acted = any((c.get("result") or {}).get("ok") for c in calls)
    if not calls:
        marks = [dict(m, ok=False) for m in marks]          # nothing was done: no step can stand
        done = 0
    missed = [m["step"] for m in marks if not m["ok"]]
    why = (f"all {len(marks)} steps hold" if not missed else
           "made no tool call" if not calls else
           f"{done} of {len(marks)} steps hold; not done: " + "; ".join(missed))
    return {"score": done / len(marks) if marks else 0.0, "steps": marks, "steps_done": done,
            "steps_total": len(marks), "why": why, "reached": acted}
