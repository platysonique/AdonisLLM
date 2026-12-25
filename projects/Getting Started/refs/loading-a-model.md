Three ways to get a model in, none needing any setup first:

1. **Scan** — if you already have model files on your computer, Settings → Model locations → Scan finds them.
2. **Import** — copy a model file you have into AdonisLLM the same way.
3. **Download** — "Find a model to download" on the Models page pulls one from the big public model library; you pick how compressed a copy to grab (smaller = less memory, a little less sharp).

Then on the Models page:
- **Load** it — choose an engine or leave it on auto. It checks the model fits in your card's memory before it starts, and refuses with the math shown rather than crashing.
- **Nickname** it — give it a plain name like "coder" or "helper." Your apps can call the nickname instead of the long model name.
- **Hot-swap** — point a nickname at a different model and the new one takes over the job mid-session, no restart.

A model loads only when you load it. Unloading is just as explicit — nothing lingers unless you leave it.
