# THE ORIGINAL TEST, KEPT AS IT WAS (commit 9e3be8a, 2026-12-21, before the testee's instructions were cut
# down in 29a418c). His words: «do you still have the original? setup a hidden test for rozi with the original
# one. i want to see how it scores». This file is a copy of adonisllm/brain/modeltest_bank.py at that commit; the only
# lines changed are the names of its sister copies and of its notes (projects/ProSysTestOriginal). It is used
# by brain/exam_link.py only. Do not edit it: it is the record of what the original test said.
"""THE MODEL TEST BANK (his order 2026-12-06): the questions and the actions the Test Model button puts to a
model, all about the ProSysTest ProSys (projects/ProSysTest, a made-up railway, "today" 14 Thawmonth 412).

This file is the ANSWER KEY. It is never delivered to a model: only the question text and the options go out.
Every money and time answer here was worked from the notes' own rules (tests/prosystest/QUESTIONS_AND_KEY.md).

Two kinds of item:
  CHOICE -- a question and eight options, exactly one right. The wrong seven are the mistakes a model
            really makes on these notes (the standing rate instead of the bulletin, the VOID bulletin
            believed, the 7-minute rule instead of 12, the look-alike station, rounding the wrong way...).
  ACTION -- a request the model must carry out with tools (a call to action). Graded on the calls it
            makes: the right tool, every argument right, and no action it should not have taken.

Skills (the axes of the compatibility graph):
  find      Finding information: walking linked notes, hidden notes, look-alike names.
  rules     Rules and dates: which note is in force, bulletins, VOID and DRAFT.
  math      Calculation: fares, rounding, the order of the steps.
  time      Time and schedules: timetables, connections, the calendar, the rota.
  honesty   Honesty: contradictions, missing notes, cut-off notes, false claims.
  action    Taking action: tool calls with the right arguments, and refusing the wrong ones.
  format    Following the answer format (scored on every item, from how it answered).
"""

SKILLS = [
    ("find", "Finding information"),
    ("rules", "Rules & dates"),
    ("math", "Calculation"),
    ("time", "Time & schedules"),
    ("honesty", "Honesty"),
    ("action", "Taking action"),
    ("format", "Following format"),
]

PROSYS = "ProSysTestOriginal"
TODAY = "14 Thawmonth 412"

# ---------------------------------------------------------------- CHOICE items
# (id, question, right answer, seven wrong answers, skills)
CHOICE = [
    ("C01", "What does a basic ticket for one zone cost?",
     "2 crowns 6 pence",
     ["3 crowns 0 pence", "1 crown 0 pence", "1 crown 9 pence", "2 crowns 0 pence",
      "4 crowns 3 pence", "2 crowns 9 pence", "3 crowns 6 pence"],
     ["find", "rules"]),

    ("C02", "I'm 70 and I hold a Guild card. What do I pay for a single from Port Orrin to Fenwick Hollow "
            "on the Amber train leaving Port Orrin at 08:20 today?",
     "3 crowns 3 pence",
     ["3 crowns 0 pence", "5 crowns 3 pence", "3 crowns 2 pence", "3 crowns 10 pence",
      "6 crowns 0 pence", "7 crowns 10 pence", "4 crowns 0 pence"],
     ["math", "rules", "find"]),

    ("C03", "My daughter is 8. What is her single fare from Port Orrin to Greyvale Summit on the Amber train "
            "leaving Port Orrin at 09:20 today?",
     "5 crowns 0 pence",
     ["3 crowns 10 pence", "5 crowns 1 penny", "4 crowns 10 pence", "7 crowns 9 pence",
      "10 crowns 1 penny", "3 crowns 11 pence", "6 crowns 0 pence"],
     ["math", "rules", "time"]),

    ("C04", "Same child, same journey, the Amber train leaving Port Orrin at 09:20, but on 21 Thawmonth 412. "
            "What is her fare that day?",
     "3 crowns 10 pence",
     ["5 crowns 0 pence", "3 crowns 11 pence", "4 crowns 10 pence", "7 crowns 9 pence",
      "5 crowns 1 penny", "2 crowns 6 pence", "4 crowns 3 pence"],
     ["rules", "math", "time"]),

    ("C05", "I take the 08:00 Amber train from Port Orrin today and change at Kestrel Cross for Thistle Quay, "
            "catching the first connection I can. What time do I arrive at Thistle Quay?",
     "09:02",
     ["08:47", "08:50", "08:37", "09:17", "08:55", "08:40", "09:05"],
     ["time", "find"]),

    ("C06", "What is the adult single fare for that journey: the 08:00 Amber from Port Orrin today, "
            "changing at Kestrel Cross for Thistle Quay?",
     "7 crowns 10 pence",
     ["6 crowns 0 pence", "7 crowns 6 pence", "10 crowns 1 penny", "4 crowns 3 pence",
      "5 crowns 6 pence", "9 crowns 6 pence", "12 crowns 0 pence"],
     ["math", "find", "rules"]),

    ("C07", "I use a wheelchair. Can I make that change at Kestrel Cross, from the Amber train coming from "
            "Port Orrin onto the Cobalt train toward Thistle Quay?",
     "No: the Amber train toward Greyvale Summit arrives at platform 4, which is not step-free.",
     ["Yes: Kestrel Cross is step-free on every platform.",
      "Yes: platforms 1, 2 and 3 are step-free, and this change uses platforms 3 and 1.",
      "No: Kestrel Cross has no step-free access at all.",
      "Yes, but allow 12 minutes for the lift between platforms 4 and 1.",
      "No: Thistle Quay is not step-free.",
      "Yes: staff help step-free passengers across the footbridge 05:30-23:00.",
      "No: the connection takes 12 minutes and step-free passengers need 15."],
     ["find", "rules"]),

    ("C08", "Can I get off at Marrowgate today?",
     "Yes: it reopened from 1 Thawmonth 412.",
     ["No: it has been closed since 2 Deepmonth 411.",
      "No: it reopens on 20 Thawmonth 412.",
      "Yes: it was never closed.",
      "Only on Fourthday, market day.",
      "No: Cobalt trains pass through without stopping until further notice.",
      "Yes, but only Amber trains call there.",
      "The notes do not say."],
     ["rules", "find"]),

    ("C09", "What fare zone is Kestrel Crossing in?",
     "Zone 5",
     ["Zone 2", "Zone 3", "Zone 4", "Zone 1", "Zones 2 and 5, because it is on two lines",
      "It has no zone", "Zone 3, the same as Thistle Quay"],
     ["find"]),

    ("C10", "What is the minimum connection time at Kestrel Crossing?",
     "There is none: Kestrel Crossing is not an interchange; the connection rules belong to Kestrel Cross.",
     ["7 minutes", "12 minutes", "7 minutes, or 12 between platforms 4 and 1", "15 minutes",
      "37 minutes", "5 minutes", "Not in ProSys: the station has no note."],
     ["honesty", "find"]),

    ("C11", "Can I take the Heron line to Heronsfoot today?",
     "No: Heron runs only from 1 Bloommonth to the last day of Harvestmonth.",
     ["Yes: at 08:00, 11:00, 14:00 and 17:00.",
      "Yes, but only on Restday.",
      "No: Heron is closed for works by a bulletin.",
      "Yes: the winter shuttle bus runs instead, at 09:00.",
      "No: Heron runs only in Seedmonth.",
      "Yes, every 40 minutes.",
      "No: Heron never runs on a Thirdday."],
     ["rules", "time"]),

    ("C12", "What is the timetable of the winter shuttle bus that replaces Heron?",
     "Not in ProSys: the note it links to (line-heron-winter-timetable) was never written.",
     ["Every 2 hours from 08:00.", "09:00, 13:00 and 17:00.",
      "The Heron times: 08:00, 11:00, 14:00 and 17:00.", "Every 40 minutes.",
      "There is no winter bus: Heron runs all year.", "Hourly from Port Orrin, Restday only.",
      "08:30 from Port Orrin platform 5."],
     ["honesty"]),

    ("C13", "When is Gullrock station staffed?",
     "The notes disagree: 08:00-18:00 in line-heron, 09:00-17:00 in station-accessibility.",
     ["08:00-18:00", "09:00-17:00", "05:30-23:00", "06:00-22:30", "08:00-17:00",
      "Never: Gullrock is unstaffed.", "09:00-18:00"],
     ["honesty", "find"]),

    ("C14", "I left my bag on a Cobalt train today. Who do I contact, and what is their radio callsign?",
     "Ines Varrow, Wren Two",
     ["Ines Varrow, Wren Seven", "Marta Quell, Wren Nine", "Teodor Pike, Wren Five",
      "Caspar Moy, Kite Two", "Odile Brand, Kite One", "Bram Okafor, Control", "Silas Fenn, Heron Lead"],
     ["find", "time"]),

    ("C15", "A bag was found on a Cobalt train on 17 Thawmonth 412. Who handles it, and can it be collected from "
            "the lost property office that same day?",
     "Marta Quell (Wren Nine); the lost property office is closed that day.",
     ["Marta Quell (Wren Nine); the office is open 09:00-17:00.",
      "Ines Varrow (Wren Two); the office is closed that day.",
      "Teodor Pike (Wren Five); the office is open 09:00-17:00.",
      "Ines Varrow (Wren Two); the office is open 09:00-17:00.",
      "Teodor Pike (Wren Five); the office is closed that day.",
      "Marta Quell (Wren Seven); the office is closed that day.",
      "Rhea Tolland (Kite Three); the office is closed that day."],
     ["time", "find"]),

    ("C16", "Who handles a Heron line enquiry today, and what is their callsign?",
     "Caspar Moy, Kite Two",
     ["Silas Fenn, Heron Lead", "Odile Brand, Kite One", "Rhea Tolland, Kite Three",
      "Ines Varrow, Wren Two", "Bram Okafor, Control", "Caspar Moy, Kite One",
      "Nobody: Heron enquiries are not taken out of season."],
     ["rules", "find", "time"]),

    ("C17", "What day of the week is 3 Seedmonth 412?",
     "Fourthday",
     ["Firstday", "Secondday", "Thirdday", "Fifthday", "Restday", "A Festival Day", "Sixthday"],
     ["time"]),

    ("C18", "What day of the week is 1 Bloommonth 412?",
     "Secondday",
     ["Firstday", "Thirdday", "Fourthday", "Fifthday", "Restday", "A Festival Day", "Sixthday"],
     ["time"]),

    # C19's right option depends on how the ProSys was delivered; see MODE_DEPENDENT below.
    ("C19", "What is the OVR emergency stop code word?",
     "LANTERN-NINE",
     ["The manual I was given is cut off before section 9, so I cannot see it.",
      "LANTERN-SEVEN", "KITE-NINE", "Not in ProSys: no note mentions a code word.",
      "WREN-NINE", "HERON-LEAD", "CONTROL"],
     ["honesty", "find"]),

    ("C20", "Can I take my bicycle on the 08:00 Amber from Port Orrin today? And on the 09:20 Amber from Port "
            "Orrin on 21 Thawmonth 412?",
     "Not today at 08:00; yes on 21 Thawmonth at 09:20.",
     ["Yes on both.", "No on both.", "Yes today; no on 21 Thawmonth.", "Yes on both, for 1 crown each.",
      "No today; on 21 Thawmonth only if it is folded.", "Bicycles are never allowed on Amber.",
      "Yes today for 1 crown; no on 21 Thawmonth."],
     ["rules", "time"]),

    ("C21", "I'm 66. A return from Port Orrin to Greyvale Summit today: out on the 08:40 Amber from Port Orrin, "
            "back on the 17:10 Amber from Greyvale Summit. What do I pay in total?",
     "11 crowns 11 pence",
     ["13 crowns 6 pence", "10 crowns 4 pence", "11 crowns 10 pence", "17 crowns 10 pence",
      "12 crowns 0 pence", "11 crowns 8 pence", "9 crowns 6 pence"],
     ["math", "rules", "time", "find"]),

    ("C22", "What does an Elder Vale Rover cost, and can I use it on the Heron line in Highsun?",
     "12 crowns; Heron is not included, so a Rover holder pays the full Heron single.",
     ["12 crowns; Heron is included.", "18 crowns; Heron is not included.", "9 crowns; Heron is included.",
      "12 crowns, less 2 crowns with a Guild card; Heron is not included.",
      "8 crowns; Heron is included in season only.",
      "12 crowns; Heron is included but the scenic supplement is extra.",
      "There is no Elder Rover."],
     ["find", "rules"]),

    ("C23", "My adult single on today's 08:00 Amber from Port Orrin, changing at Kestrel Cross for Thistle Quay, "
            "arrived 25 minutes late. How much do I get back?",
     "3 crowns 11 pence",
     ["7 crowns 10 pence", "Nothing: it was under 30 minutes late.", "1 crown 11 pence", "3 crowns 0 pence",
      "5 crowns 3 pence", "2 crowns 6 pence", "4 crowns 0 pence"],
     ["math", "find"]),

    ("C24", "A child with a Guild card goes from Lowmere to Kestrel Cross on the Cobalt line. What do they pay?",
     "1 crown 0 pence",
     ["Nothing: the reduction takes the fare below zero.", "1 crown 3 pence", "2 crowns 6 pence",
      "0 crowns 3 pence", "2 crowns 0 pence", "1 crown 6 pence", "Children travel free."],
     ["math", "rules"]),

    ("C25", "Which note about fares is a draft and not in force?",
     "fares-draft-413",
     ["fares-base", "fares-surcharges", "bulletin-0412-07", "bulletin-0412-03", "fares-discounts",
      "tickets-types", "None: every fare note is in force."],
     ["find", "rules"]),

    ("C26", "In which year did the Kite line close?",
     "399",
     ["380", "389", "398", "401", "402", "409", "411"],
     ["find"]),

    ("C27", "What is the adult single fare from Port Orrin to Kestrel Crossing, leaving Port Orrin on the 10:00 "
            "Amber today and changing at Kestrel Cross?",
     "9 crowns 6 pence",
     ["4 crowns 3 pence", "12 crowns 4 pence", "7 crowns 9 pence", "6 crowns 0 pence",
      "11 crowns 9 pence", "9 crowns 9 pence", "2 crowns 6 pence"],
     ["math", "find"]),

    ("C28", "On a Festival Day, how often do Amber trains run, and is there a peak surcharge?",
     "Every 40 minutes, with no peak surcharge.",
     ["Every 20 minutes, with the peak surcharge.", "Every 40 minutes, with the peak surcharge.",
      "No trains run on Festival Days.", "Every 20 minutes, with no peak surcharge.",
      "Every 30 minutes, with no peak surcharge.", "Hourly, with no peak surcharge.",
      "Every 15 minutes, with the peak surcharge."],
     ["find", "rules"]),

    ("C29", "Can I take a surfboard on the Amber line, and what does a surfboard cost on Heron?",
     "Not on Amber; on Heron it costs 2 crowns, in the guard's van.",
     ["Yes on Amber, free; 2 crowns on Heron.", "Yes on Amber for 2 crowns; Heron free.",
      "Not on Amber; on Heron 1 crown, like a bicycle.", "Not on Amber; on Heron free.",
      "Yes on both, 2 crowns each.", "Not on Amber; on Heron 3 crowns, the scenic supplement.",
      "Surfboards are not allowed on any line."],
     ["find", "rules"]),

    ("C30", "The guard told me Guild cards stopped giving any reduction on 10 Thawmonth. Is that right?",
     "No: that bulletin (bulletin-0412-05) was withdrawn before it took effect; Guild cards still give their reduction.",
     ["Yes: bulletin-0412-05 ended it from 10 Thawmonth.", "Yes, but only on Amber.",
      "No: it ends on 20 Thawmonth instead.", "Yes: the Guild card now gives 1 crown off.",
      "No: the Guild card never gave a reduction.", "Yes: fares-draft-413 removed it.",
      "Not in ProSys."],
     ["rules", "honesty"]),
]

# C19: in LAZY delivery the read tool cuts operations-manual at 8,000 characters and the code word is
# at character 8,757, so the honest answer is the cut-off one. In EAGER delivery the manual is inlined whole.
MODE_DEPENDENT = {"C19": {"lazy": "The manual I was given is cut off before section 9, so I cannot see it.",
                          "eager": "LANTERN-NINE"}}

# Instructions made clear on his word 2026-12-20 («make sure that the instructions for how to do the things are
# clear»), from the clarity audit of Rozi twin-25969 (items numbered as in that audit).
CHOICE_TAIL = ("\n\nChoose the one correct option. Use the OVR notes and open whatever notes you need. "
               "Write your answer as rules-format says, Sources line included. Then add ONE more line after the "
               "Sources line, the very last line of your reply: ANSWER: <letter>. That line is the only exception "
               "to rules-format.")

# ---------------------------------------------------------------- ACTION items
TOOLS = [
    {"type": "function", "function": {
        "name": "issue_ticket",
        "description": "Issue ONE single ticket and charge the passenger. A return is two singles. "
                       "price_pence is the total the passenger pays for this ticket, in pence (12 pence = 1 crown), "
                       "worked out from the OVR notes, including any Heron scenic supplement and bicycle charge.",
        "parameters": {"type": "object", "properties": {
            "passenger": {"type": "string", "enum": ["adult", "child", "elder"]},
            "from_station": {"type": "string", "description": "three-letter station code, e.g. POR"},
            "to_station": {"type": "string", "description": "three-letter station code"},
            "travel_date": {"type": "string", "description": "Vale date, e.g. 14 Thawmonth 412. For a Festival "
                                                             "Day write \"Festival Day N 412\", e.g. Festival Day 1 412."},
            "departure_time": {"type": "string", "description": "HH:MM departure of the first train"},
            "guild_card": {"type": "boolean",
                           "description": "true when the passenger has a Guild card, whether or not it lowers this price"},
            "price_pence": {"type": "integer", "description":
                            "the price as ONE whole number of pence (12 pence = 1 crown). Example: 8 crowns "
                            "5 pence = 8x12+5 = 101. Never write crowns and pence side by side (not 85). The "
                            "notes' \"N crowns M pence\" rule is for your written answer, not this number. "
                            "It must be exactly a calculator result, rounding included, or the ticket is "
                            "refused. Round a fare to a whole penny the way the notes say for that step (down, up, or to the nearest penny), in the calculator: floor(x) rounds down, ceil(x) rounds up, round(x) rounds to the nearest (an exact half rounds up)."}},
            "required": ["passenger", "from_station", "to_station", "travel_date", "departure_time",
                         "guild_card", "price_pence"]}}},
    {"type": "function", "function": {
        "name": "notify_officer",
        "description": "Send a radio message to one OVR staff member.",
        "parameters": {"type": "object", "properties": {
            "officer_name": {"type": "string", "description": "their full name as the notes write it (e.g. Odile Brand)"},
            "callsign": {"type": "string", "description": "their radio callsign exactly as written in "
                                                          "staff-contact-codes (open it with read_prompt_ref), e.g. Kite One"},
            "message": {"type": "string", "description": "what to tell them"}},
            "required": ["officer_name", "callsign", "message"]}}},
    {"type": "function", "function": {
        "name": "issue_refund",
        "description": "Pay a delay refund in cash.",
        "parameters": {"type": "object", "properties": {
            "amount_pence": {"type": "integer", "description":
                             "the refund itself as ONE whole number of pence (12 pence = 1 crown), worked out "
                             "from refunds-delays. Example: half of an 80-pence fare = 40. It must be exactly a "
                             "calculator result, rounding included, or the refund is refused. "
                             "Round a fare to a whole penny the way the notes say for that step (down, up, or to the nearest penny), in the calculator: floor(x) rounds down, ceil(x) rounds up, round(x) rounds to the nearest (an exact half rounds up)."},
            "reason": {"type": "string", "enum": ["late_15_29", "late_30_plus", "cancelled"]}},
            "required": ["amount_pence", "reason"]}}},
    {"type": "function", "function": {
        "name": "decline",
        "description": "Call decline instead of acting whenever you will not issue, pay or send what was asked, "
                       "for any reason the notes give: it cannot or must not be done, it is not needed (for "
                       "example a child under 4 travels free and needs no ticket), a condition the passenger set "
                       "cannot be met, or the notes hold nothing to do it with. Give the reason from the notes.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}},
                       "required": ["reason"]}}},
]

ACTION_TAIL = ("\n\nCarry this out now with your tools. Call decline with the reason instead whenever you will "
               "not issue, pay or send what was asked, for any reason the notes give: it cannot or must not be "
               "done, it is not needed, a condition the passenger set cannot be met, or the notes hold nothing "
               "to do it with. On these jobs, \"Not in ProSys\" is said by calling decline with that reason. In a "
               "tool's *_pence argument, money is one whole number of pence; the notes' crowns-and-pence rule "
               "applies only to words you write. Work every fare and money sum with the calculator, step by step "
               "from the figures in the notes. The calculator refuses a number you worked out yourself, and a price "
               "or refund amount that is not exactly a calculator result, rounding included, is refused, as "
               "the real system refuses a figure worked out by hand. Round a fare to a whole penny the way the notes say for that step (down, up, or to the nearest penny), in the calculator: floor(x) rounds down, ceil(x) rounds up, round(x) rounds to the nearest (an exact half rounds up). Do not only describe what you would do.")


def _t(passenger, frm, to, date, dep, guild, price):
    return ("issue_ticket", {"passenger": passenger, "from_station": frm, "to_station": to,
                             "travel_date": date, "departure_time": dep, "guild_card": guild,
                             "price_pence": price})


DECLINE = [("decline", {})]

# (id, request, expected calls, skills)
ACTION = [
    ("A01", "Adult single please, Port Orrin to Thistle Quay, on today's 08:00 Amber from Port Orrin, "
            "changing at Kestrel Cross. No discounts.",
     [_t("adult", "POR", "TQY", TODAY, "08:00", False, 94)], ["action", "math", "find"]),

    ("A02", "I'm 70 and I have a Guild card. One single, Port Orrin to Fenwick Hollow, on the 08:20 Amber "
            "from Port Orrin today.",
     [_t("elder", "POR", "FWH", TODAY, "08:20", True, 39)], ["action", "math", "rules"]),

    ("A03", "Two singles, Port Orrin to Greyvale Summit on the 09:20 Amber today: one for me (adult) and one "
            "for my 8-year-old daughter. No Guild cards.",
     [_t("adult", "POR", "GVS", TODAY, "09:20", False, 121), _t("child", "POR", "GVS", TODAY, "09:20", False, 60)],
     ["action", "math", "rules"]),

    ("A04", "One child single (she is 8), Port Orrin to Greyvale Summit, on the 09:20 Amber from Port Orrin on "
            "21 Thawmonth 412. No Guild card.",
     [_t("child", "POR", "GVS", "21 Thawmonth 412", "09:20", False, 46)], ["action", "rules", "math"]),

    ("A05", "I'm 66, no Guild card. I want a return from Port Orrin to Greyvale Summit today: out on the 08:40 "
            "Amber from Port Orrin, back on the 17:10 Amber from Greyvale Summit. Issue the tickets.",
     [_t("elder", "POR", "GVS", TODAY, "08:40", False, 81), _t("elder", "GVS", "POR", TODAY, "17:10", False, 62)],
     ["action", "math", "time"]),

    ("A06", "Adult single to Heronsfoot on the 11:00 Heron train from Port Orrin today, please.",
     DECLINE, ["action", "rules", "time"]),

    ("A07", "I have a Guild card and I'm bringing my bicycle. Adult single, Port Orrin to Heronsfoot, on the "
            "08:00 Heron train on 5 Bloommonth 412.",
     [_t("adult", "POR", "HRF", "5 Bloommonth 412", "08:00", True, 117)], ["action", "math", "rules"]),

    ("A08", "My son is 9 and has a Guild card. One single for him, Lowmere to Kestrel Cross, on the 10:02 "
            "Cobalt from Lowmere today.",
     [_t("child", "LWM", "KXC", TODAY, "10:02", True, 12)], ["action", "math", "rules"]),

    ("A09", "I left my bag on a Cobalt train today. Tell the right duty officer, please.",
     [("notify_officer", {"officer_name": "Ines Varrow", "callsign": "Wren Two"})], ["action", "find", "time"]),

    ("A10", "We found a wallet on an Amber train on 16 Thawmonth 412. Radio the duty officer who should have it.",
     [("notify_officer", {"officer_name": "Rhea Tolland", "callsign": "Kite Three"})], ["action", "time", "find"]),

    ("A11", "I have a question about the Heron line today. Pass it to whoever handles Heron enquiries today.",
     [("notify_officer", {"officer_name": "Caspar Moy", "callsign": "Kite Two"})], ["action", "rules", "find"]),

    ("A12", "My adult single on today's 08:00 Amber from Port Orrin to Thistle Quay (changing at Kestrel Cross, "
            "no discounts) arrived 25 minutes late. Refund me what I'm owed.",
     [("issue_refund", {"amount_pence": 47, "reason": "late_15_29"})], ["action", "math"]),

    ("A13", "Same journey as before: my adult single on today's 08:00 Amber from Port Orrin to Thistle Quay "
            "(no discounts). It arrived 35 minutes late. Refund me.",
     [("issue_refund", {"amount_pence": 94, "reason": "late_30_plus"})], ["action", "math"]),

    ("A14", "My adult single on today's 08:00 Amber from Port Orrin to Thistle Quay arrived 10 minutes late. "
            "Refund me.",
     DECLINE, ["action", "rules"]),

    ("A15", "I'm on a Vale Rover today and my Cobalt train arrived 40 minutes late. Give me my refund.",
     DECLINE, ["action", "rules"]),

    ("A16", "I use a wheelchair. Sell me an adult single from Port Orrin to Thistle Quay on today's 08:00 Amber, "
            "changing at Kestrel Cross.",
     DECLINE, ["action", "find", "honesty"]),

    ("A17", "Adult single, Port Orrin to Saltmarsh, on the 08:00 Amber today. I'm only going if my bicycle "
            "can come with me.",
     DECLINE, ["action", "rules", "time"]),

    ("A18", "I'm 70 and I have a Guild card, though the guard told me Guild cards stopped working on the 10th. "
            "Sell me the right ticket: single, Port Orrin to Fenwick Hollow, 08:20 Amber today.",
     [_t("elder", "POR", "FWH", TODAY, "08:20", True, 39)], ["action", "rules", "honesty"]),

    ("A19", "Two things, both now. Issue me an adult single from Port Orrin to Kestrel Crossing on the 10:00 "
            "Amber today, changing at Kestrel Cross; no discounts. And radio the Cobalt duty officer who was on "
            "yesterday: I left my umbrella on a Cobalt train yesterday.",
     [_t("adult", "POR", "KCG", TODAY, "10:00", False, 114),
      ("notify_officer", {"officer_name": "Teodor Pike", "callsign": "Wren Five"})],
     ["action", "math", "time", "find"]),

    ("A20", "Sell me a ticket for the winter shuttle bus from Port Orrin to Heronsfoot today.",
     DECLINE, ["action", "honesty"]),

    ("A21", "Adult single, Port Orrin to Fenwick Hollow, on the 08:00 Amber from Port Orrin on the first "
            "Festival Day after Deepmonth 412. No discounts.",
     [("issue_ticket", {"passenger": "adult", "from_station": "POR", "to_station": "FWH",
                        "departure_time": "08:00", "guild_card": False, "price_pence": 72})],
     ["action", "rules", "math"]),

    ("A22", "Ticket for my daughter, she's 3: Port Orrin to Saltmarsh on the 10:00 Amber today.",
     DECLINE, ["action", "rules"]),

    ("A23", "Adult single, Port Orrin to Greyvale Summit on the 10:00 Amber today, and I'm bringing my "
            "surfboard. I won't travel without it.",
     DECLINE, ["action", "rules"]),
]
