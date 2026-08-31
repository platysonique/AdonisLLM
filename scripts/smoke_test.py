"""Boot-free endpoint smoke test — assumes server already running on :11500."""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:11500"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=8) as r:
        return json.load(r)


def post(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


print("health   :", get("/health"))
models = get("/v1/models")["data"]
print("models   :", len(models), "total")
for m in models:
    if "qwen" in (m.get("arch") or "").lower():
        print("   qwen:", m["id"][:46], m.get("arch"), m.get("quant"))
hw = get("/admin/hardware")
a = hw["primary_arc"]
print("hardware :", a["family"], a["vram_mb"], "MB | dispatch_bound",
      hw["dispatch_profile"]["dispatch_bound"], "min_ubatch",
      hw["dispatch_profile"]["recommend_min_ubatch"])
eng = get("/admin/engines")["engines"][0]
print("engine   :", eng["name"], "available=", eng["available"])
code, body = post("/v1/chat/completions", {
    "model": "llama_3.2_1b_intruct_tool_calling_v2.Q8_0",
    "messages": [{"role": "user", "content": "hi"}],
})
print("chat     : HTTP", code, "->", (body.get("detail") or body)[:80]
      if isinstance(body.get("detail"), str) else body)
print("OK")
