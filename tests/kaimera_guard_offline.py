import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adonisllm.engines.kaimera as K
from adonisllm.engines.base import GenerationRequest, SamplingParams, ChatMessage

class T(K.KaimeraEngine):
    POOL = 200_000
    @property
    def loaded_ctx(self): return self.POOL

def make():
    e = T(); e._shared_kv = True; e._split_cells = False; e._bytes_ok = True
    e.calls = []
    async def slot_action(child, sid, action, client, fname=None, bytes_=False):
        e.calls.append((("reader" if child is e._prefill else "talker"), sid, action, bytes_))
        if action == "save" and fname:
            open(K._fast_dir("kaimera_slots") / fname, "wb").write(b"x" * 10)
    e._slot_action = slot_action
    async def place(toks, sid, client):
        e._slot_tokens[sid] = toks[:-1]; e.calls.append(("place", sid, len(toks))); return None
    e._place_tokens = place
    return e

def req(n_tok, max_tokens=None):
    r = GenerationRequest(model="m", messages=[ChatMessage(role="user", content="x")], sampling=SamplingParams(max_tokens=max_tokens))
    return r

async def prep(e, toks, max_tokens=None):
    async def rendered(r, c): e._last_tokens = toks; return "p", len(toks)
    e._rendered_prompt = rendered
    e.calls.clear()
    return await e._shared_prepare(req(len(toks), max_tokens), None)

async def main():
    kilo = list(range(171_000)); guest_small = [9] * 800 + list(range(5000, 5800))
    # A: Kilo in slot 0, a small guest fits beside it -> nothing moved
    e = make(); await prep(e, kilo + [1])
    await prep(e, guest_small)
    moves = [c for c in e.calls if c[2] in ("erase", "save")]
    print("A fits beside:", "no moves" if not any(c[0] in ("reader","talker") and c[2] in ("save",) for c in e.calls) and getattr(e, "guard_moves", 0) == 0 else e.calls)
    # B: a 40K guest does not fit beside 171K -> Kilo parked with bytes, erased on both
    e = make(); await prep(e, kilo + [1])
    guest_big = [7] * 40_000
    await prep(e, guest_big)
    print("B park:", [c for c in e.calls if c[0] in ("reader","talker")][:4], "evicted tokens:", len(e._evicted["tokens"]) if e._evicted else None, "slots:", [len(h or ()) for h in e._slot_tokens])
    # C: Kilo comes back with 9K more -> swapped back from RAM, guest erased, then the tail read
    back = kilo + list(range(900_000, 909_000)) + [1]
    await prep(e, back)
    print("C swap back: last_swap", {k: e.last_swap[k] for k in ("slot","tokens")}, "now parked:", e._evicted and len(e._evicted["tokens"]))
    assert e.last_swap["tokens"] == 171001 and e._evicted and len(e._evicted["tokens"]) == 39999
    # D: no bytes mode (live builds): the big one is erased on both, never left to the reader
    e = make(); e._bytes_ok = False; await prep(e, kilo + [1]); await prep(e, guest_big)
    print("D erase only:", [c for c in e.calls if c[0] in ("reader","talker")][:2], "evicted:", e._evicted)
    # E: small conversation (< 8192) pushed out -> erased, not parked
    e = make(); await prep(e, [3] * 5000); e.POOL = 6000; await prep(e, [4] * 3000)
    print("E small erased:", [c for c in e.calls if c[0] in ("reader","talker")][:2], "evicted:", e._evicted)
asyncio.run(main())
