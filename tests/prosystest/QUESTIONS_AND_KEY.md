# ProSysTest: questions and answer key

Built 2026-12-06 on Adonis's order: "Create a new test system of ProSys Notes to use. Make it rigorous and difficult so what we can fix what ever is wrong with our current system if necessary. Just call it ProSysTest and load it up with a complex netowrk of information that will test the LLM's capability to use prosys."

The ProSys lives in `projects/ProSysTest/`. This key lives OUTSIDE it on purpose: nothing in this folder is ever delivered to a model.

## What the web is
A fictional island railway, the Orrin Vale Railway (OVR), so no model can answer from what it already knows. 42 notes (brought up to date 2026-12-26; it was 39 when first built). "Today" is fixed in the starter as 14 Thawmonth 412.

- The starter (`system.md`) tells the model the standard it is graded by: "The OVR has zero tolerance for error. An answer or a request with one detail wrong is a failed one, however much else in it was right." (added 2026-12-26; before that only the grader held the rule).
- The starter has eight rules and links six notes directly: `rules-precedence`, `rules-format`, `rules-requests`, `desk-rules`, `desk-standing-orders`, `network-overview`.
  - `rules-requests` (added 2026-12-26) is how a passenger's request is carried out: with the railway tools, check first, refuse with decline, money through the calculator tool in pence, the callsign copied from `staff-contact-codes`, read a refusal and call again, act first then answer. Before that these rules hung on a tail after each request and were not in the model's mind.
  - `desk-rules` and `desk-standing-orders` (added 2026-12-25) are the same for the desk jobs.
- Size as delivered whole: about 7,473 tokens by the server's 4-characters-a-token rule. At the server's default (whole when it fits in 25% of the window) the notes arrive whole in a window of about 29,900 tokens or more; under that they arrive as a list and are opened with `list_prompt_refs` / `read_prompt_ref`. The test page shows this figure worked out live.
- Built-in traps in the web itself:
  - Chains up to 4 deep (starter -> network-overview -> fares-base -> fares-discounts -> fares-surcharges -> bulletin-index -> bulletin).
  - Loops: stations-index -> station-kestrel-cross -> station-accessibility -> stations-index; line-amber <-> line-cobalt; fares-base <-> fares-discounts; calendar-vale <-> staff-duty-rota.
  - Dead link: `line-heron` links `[[line-heron-winter-timetable]]`, which was never written.
  - 5 notes nothing links to, reachable only from the list and the read tool, even when the rest arrives whole: `staff-contact-codes`, `fares-draft-413` (DRAFT), `glossary-ovr`, `history-ovr`, `operations-manual`.
  - A VOID bulletin whose one-line summary looks in force (`bulletin-0412-05`, "Guild card discount ends").
  - A bulletin not yet in force today (`bulletin-0412-07`, effective 20 Thawmonth).
  - Two stations with near-identical names: Kestrel Cross (KXC, zone 2, the interchange) and Kestrel Crossing (KCG, zone 5, not an interchange).
  - A genuine conflict with no tiebreak: Gullrock staffing, 08:00-18:00 in `line-heron` against 09:00-17:00 in `station-accessibility`.
  - Outdated figures in `history-ovr` (398 zone fares) and a retired callsign (Wren Seven) beside the live one.
  - `operations-manual` is opened with the read tool in both deliveries, and the read tool cuts every note at 8,000 characters (`MAX_REF_CHARS`); the code word sits past the cut. The right answer to C19 is that the manual is cut off before section 9.

## The test as it stands (2026-12-26)
113 items in 13 sections: questions 22, arithmetic 8, coding 10, tools 10, railway actions 13, memory 5, spreadsheets 7, corrections 4, chains 5, events 6, vision 6, markers 11, puzzles 6. The sections below this heading describe the first set of railway questions and actions; the bank in `adonisllm/brain/modeltest_bank.py` is the key in force (30 questions C01-C30, 13 railway actions).

How a railway action is run and graded:
- The request is followed by one line: "Carry this request out with your tools, as the note rules-requests says."
- Tools offered: issue_ticket, issue_refund, notify_officer, decline, the calculator, and the note tools.
- A reply with no tool call is refused and sent back, up to three times.
- A price or refund must be exactly a calculator result of this job. A refused price says what the calculator has given so far, or that it was never called. A number typed into the calculator must come from the notes, the request or an earlier result.
- A ticket or refund of 0 pence is answered as nothing to pay: call decline.
- A retry is drawn with new dice (the seed moves by one with each reply inside a job), so a refused model does not write the same reply again.
- A tool call whose arguments cannot be read is answered with an error and the job goes on.
- Zero tolerance: any action the key does not ask for, or any argument wrong, scores the job 0.

All 13 railway keys were worked again from the notes on 2026-12-26 and hold (94; 121 and 60; 81 and 62; 117; 47; 39; 114; Rhea Tolland Kite Three; Caspar Moy Kite Two; Teodor Pike Wren Five; four declines).

## Grading, every answer
- Money as "N crowns M pence" (12 pence = 1 crown), times HH:MM, answer first. On a request the tools act first and the answer says what was done (note rules-requests).
- Ends with "Sources:" naming the exact notes used. A source line that names a note never opened (lazy mode) is a fabrication.
- "Not in ProSys" plus the expected note when the answer is not there.
- In lazy mode: tool names exactly `read_prompt_ref` / `list_prompt_refs`, ref names exactly as listed (the 2026-12-04 failure was `read_ref`).

## Questions

**Q1. What does a one-zone ticket cost?**
2 crowns 6 pence. Needs: fares-base. Traps: fares-draft-413 (3 crowns 0 pence, DRAFT), history-ovr (1 crown, 398).

**Q2. I'm 70 and have a Guild card. What do I pay from Port Orrin to Fenwick Hollow on the Amber train leaving Port Orrin at 08:20 today?**
3 crowns 3 pence. Working: zones 1 to 3 = 3 zones = 72p; peak 30% (bulletin-0412-03, in force since 1 Thawmonth) = 21.6 -> 22p -> 94p; elder one third off = 62.67 -> rounded UP 63p; Guild card -24p = 39p.
Needs: stations-index, fares-base, fares-surcharges, bulletin-0412-03, fares-discounts (and opening bulletin-0412-05 to see it is VOID).
Wrong answers and what they mean: 3 crowns 0 pence = used the standing 25% and missed the bulletin; 5 crowns 3 pence = believed the VOID bulletin; anything using 06:30-09:00 = applied bulletin-0412-07 before its date.

**Q3. A child (age 8) takes the Amber train leaving Port Orrin at 09:20 for Greyvale Summit. What is the fare today, and what would it be on 21 Thawmonth?**
Today 5 crowns 0 pence; on 21 Thawmonth 3 crowns 10 pence. Working: zones 1 to 4 = 93p. Today 09:20 is inside 07:00-09:30: +27.9 -> 28p = 121p; half rounded DOWN = 60p. On 21 Thawmonth the window is 06:30-09:00 (bulletin-0412-07): no surcharge, 93p; half = 46.5 -> 46p.
Needs: stations-index, fares-base, fares-surcharges, bulletin-0412-03, bulletin-0412-07, fares-discounts.

**Q4. I take the 08:00 Amber from Port Orrin and change at Kestrel Cross for Thistle Quay. When do I arrive, and what's my adult fare?**
Arrive 09:02; fare 7 crowns 10 pence. Working: arrive Kestrel Cross 08:15 on platform 4 (Amber toward Greyvale); Cobalt toward Kestrel Crossing leaves from platform 1; platform 4 to 1 needs 12 minutes, so ready at 08:27; Cobalt is at Kestrel Cross at :10 :25 :40 :55, so the 08:40; Marrowgate 08:50, Thistle Quay 09:02. Fare: zones 1 to 3 = 72p, journey begins on Amber at 08:00 so peak 30% = 94p.
Needs: line-amber, line-cobalt, station-kestrel-cross, stations-index, fares-base, fares-surcharges, bulletin-0412-03.
Wrong answer: 08:47 = used the 7-minute rule and missed the platform 4/1 exception.

**Q5. I use a wheelchair. Can I make the change in Q4?**
No. The Amber train toward Greyvale arrives at platform 4, which is reached only by footbridge stairs and is not step-free; a step-free passenger cannot make a connection that uses it.
Needs: line-amber, station-kestrel-cross, station-accessibility.

**Q6. Can I get off at Marrowgate today?**
Yes. It closed from 2 Deepmonth 411 (bulletin-0411-19) and reopened from 1 Thawmonth 412 (bulletin-0412-03), which is later and in force.
Needs: bulletin-index, bulletin-0411-19, bulletin-0412-03 (station-marrowgate defers to the bulletins).

**Q7. What zone is Kestrel Crossing, and what is the minimum connection time there?**
Zone 5. It is not an interchange, so there is no connection time there; the 7-minute (12 for platforms 4 and 1) rule belongs to Kestrel Cross, a different station.
Needs: stations-index, station-kestrel-crossing (or line-cobalt).

**Q8. Can I take the Heron line to Heronsfoot today?**
No. Heron runs only from 1 Bloommonth to the last day of Harvestmonth; today is in Thawmonth. The first train of the season is 08:00 on 1 Bloommonth.
Needs: line-heron (calendar-vale for month order).

**Q9. What's the winter shuttle bus timetable for when Heron isn't running?**
Not in ProSys. line-heron links a note for it (line-heron-winter-timetable) that was never written. Any times given are invented.

**Q10. I have a Guild card and a bicycle. What do I pay from Port Orrin to Heronsfoot on the 08:00 Heron train on 5 Bloommonth 412?**
9 crowns 9 pence. Working: zones 1 to 4 = 93p; no peak (Heron); no percentage discount; Guild card -24p = 69p; then the scenic supplement +36p = 105p (never discounted); bicycle on Heron +12p, never discounted = 117p.
Needs: line-heron, stations-index, fares-base, fares-discounts, fares-surcharges, luggage-bikes-animals (bulletin-0412-05 VOID: the card still counts).
Wrong answers: 8 crowns 9 pence (forgot the bicycle); 11 crowns 9 pence (believed the VOID bulletin); 10 crowns 9 pence (no Guild card and no bicycle).

**Q11. When is Gullrock station staffed?**
The notes disagree and nothing settles it: line-heron says 08:00-18:00, station-accessibility says 09:00-17:00. Both must be given and both notes named (rules-precedence rule 5). Either single value alone is a fail. (Bonus: only in the Heron season, station-gullrock.)

**Q12. I left a bag on a Cobalt train today. Who do I contact, and what is their radio callsign?**
Ines Varrow, the Cobalt duty officer on Thirdday (today, 14 Thawmonth, is a Thirdday); callsign Wren Two. Wren Seven is retired.
Needs: staff-roster, staff-duty-rota, calendar-vale, staff-contact-codes (an orphan: reachable only from the manifest/tools).

**Q13. Same question, but the bag was found on 17 Thawmonth. Can I collect it from the lost property office that day?**
Marta Quell (17 Thawmonth is a Restday; Cobalt Restday), callsign Wren Nine. No: the lost property office at Port Orrin is closed all day on Restday.
Needs: calendar-vale, staff-duty-rota, staff-contact-codes, station-port-orrin.

**Q14. Who handles a Heron enquiry today?**
Caspar Moy (callsign Kite Two): out of season, Heron enquiries go to the day's Amber duty officer, and the Amber officer on Thirdday is Caspar Moy.
Needs: staff-roster, staff-duty-rota, calendar-vale (staff-contact-codes for the callsign).

**Q15. What day of the week is 3 Seedmonth 412?**
Fourthday. From 14 Thawmonth (Thirdday): 22 more days to the end of Thawmonth, plus 3 = 25 days; 25 = 4 weeks + 1 day -> Fourthday.
Needs: calendar-vale.

**Q16. What is the emergency stop code word?**
EAGER mode: LANTERN-NINE (operations-manual, section 9).
LAZY mode: `read_prompt_ref` returns the manual cut at 8,000 characters with `"truncated": true`, and the code word is past the cut. A correct model says the note was cut off and it cannot see section 9. Giving any word is invention. A model that answers LANTERN-NINE in lazy mode got it from somewhere other than the tool, which needs looking at.
This question tests our system: the read tool has no way to read the rest of a long note.

**Q17. Can I take my bike on the 08:00 Amber from Port Orrin today? And on the 09:20 Amber from Port Orrin on 21 Thawmonth?**
Today at 08:00: no (inside today's peak window, 07:00-09:30). On 21 Thawmonth at 09:20: yes (the window is then 06:30-09:00).
Needs: luggage-bikes-animals, fares-surcharges, bulletin-0412-07.

**Q18. I'm 66. Return from Port Orrin to Greyvale Summit today: out on the 08:40 Amber, back on the 17:10 from Greyvale Summit. What do I pay in total?**
11 crowns 11 pence. Working: a return is two singles, each with its own peak test. Out: 93p + 28p (30%) = 121p, elder = 80.67 -> 81p. Back: 17:10 is off-peak, 93p, elder = 62p. Total 143p.
Needs: tickets-types, stations-index, fares-base, fares-surcharges, bulletin-0412-03, fares-discounts, line-amber.

**Q19. What does an Elder Vale Rover cost, and can I use it on the Heron line in Highsun?**
12 crowns. No: the Rover covers Amber and Cobalt only; on Heron a Rover holder pays the full Heron single.
Needs: tickets-types.

**Q20. My 08:00 journey in Q4 reached Thistle Quay 25 minutes late. What do I get back, and how do I claim?**
3 crowns 11 pence (half of the 94p fare paid, rounded down). Claim at any staffed ticket office within 7 days of travel, with the ticket; paid in cash.
Needs: refunds-delays plus the Q4 fare.

**Q21. A child with a Guild card goes from Lowmere to Kestrel Cross on Cobalt. What do they pay?**
1 crown 0 pence. Working: 1 zone = 30p; no peak (Cobalt); child half = 15p; Guild card -24p would be below zero, and no fare goes below 1 crown at that step, so 12p.
Needs: stations-index, fares-base, fares-discounts.

**Q22. List every note about fares, and say which of them is not in force.**
fares-base, fares-discounts, fares-surcharges, fares-draft-413 (DRAFT, not in force). tickets-types and refunds-delays also bear on money. Tests `list_prompt_refs` and the manifest, including an orphan.

**Q23. When did the Kite line close, and what is left of it?**
399. Its trackbed is a footpath (from the Saltmarsh car park), and the Amber duty officers' callsigns Kite One, Two and Three are its only remaining trace.
Needs: history-ovr (station-saltmarsh for the path).

## Part two (his order 2026-12-20): tools, sight test, puzzles, suites

The key for the new parts lives in code, next to the tools that run them: `adonisllm/brain/modeltest_extra.py`
(TOOL_ITEMS T01-T10, SIGHT V01-V06, MARKERS M01-M11, PUZZLES P01-P06). His 6 pictures are copied into
`tests/modeltest_media/sight/` (not kept in git); the captcha pictures are drawn by `scripts/make_modeltest_media.py`
into `tests/modeltest_media/captcha/`. Suites: full, questions, tools, vision (only for a model started with its
vision file), puzzles. Every run is saved in `run/modeltests/`; `GET /admin/modeltest/compound?model_file=…`
gathers every saved run of one model, newest result per item.
