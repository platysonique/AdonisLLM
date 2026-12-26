The Tests page answers two questions about a model, in plain terms:

- **The model test** — grades how well a model actually does a set of jobs. It is 113 items in thirteen sections, each with its own score: questions, arithmetic (a calculator is offered), coding (the model's code is really run and checked), tool use, railway actions, memory, spreadsheets, corrections, multistep chains, events, vision, markers and puzzles. A model that cannot see pictures takes 92 of them.
- **The speed test** — one standard prompt, run three times with the first thrown away. It shows how fast the model reads and how fast it writes, in tokens a second and words a second, and where the time went. It shows speed only: whether an answer is right is the model test's job.
- **The probability drive** — a calculator model of the Kaimera engine on this machine. It has an on and off switch on its tab.

How to use it as a newcomer: when you can't decide between two models, test both and let the scores and the speed decide. A small model that scores well on the job you care about beats a big slow one that's overkill.

**Each section runs easy to hard.** Railway actions ask the model to sell, refund, radio or refuse by the rules. The five desk sections give it a working desk: it writes to a memory, fills in spreadsheets, takes corrections, chains one tool's answer into the next, and reacts when something goes off (a stock alert, a cancelled appointment, a door alarm). Every tool call really changes the desk, and a job is marked step by step from the state the desk ends in. A model that makes no tool call scores nothing on that job, whatever it says it did.

**How much context the test needs.** A notice at the top of the Tests page says how many tokens the test's notes take, how much room a model needs to hold them all, and whether the loaded model has it.

**Stopping a test keeps what was answered.** A stopped run stays on screen with a Continue button that asks only the items it had not reached.

**Retest any part and the whole test updates.** Every finished run joins that exact model file's earlier results, and the scores are worked out again.

**If the speed test warns that the engine is still holding earlier conversations,** clear them first: writing reads across everything the engine holds, so a run with old conversations left behind comes out slower than the model can go.

**Bringing an old test up to date.** When the test gains new items, a model that was already tested does not need the whole thing again. Pick the model on the Tests page: if that exact model file has a saved test, a button offers to run only what is new to it, and the result joins its earlier test.

**Deleting a saved test.** Right-click a run in the list of past tests and choose Delete.
