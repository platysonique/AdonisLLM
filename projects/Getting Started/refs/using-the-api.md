AdonisLLM speaks the same language as the big online AI services (the "OpenAI" style), so almost any app, tool, or snippet of code written for those works against it — you just point it at your own machine instead of the internet.

The two things to change in someone else's example:
- **The address** — point it at the server's own "/v1" address instead of the online one.
- **The key** — there's no account to pay for, so any placeholder key works.

For the model name they can use the real model name, a **nickname** they set on the Models page, or the word **auto** to mean "whatever model is loaded right now."

That's the whole trick: existing chat apps, coding assistants, and scripts don't need rewriting — they just talk to this instead. There's also a built-in page that lists every available command for the curious.
