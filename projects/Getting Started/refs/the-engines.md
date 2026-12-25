An "engine" is the way AdonisLLM actually runs a model on your hardware. You don't have to choose — "auto" picks for you — but here's what's under the hood:

- **Vulkan** — the speed lane. Works on any graphics card, not just Intel. Fastest for everyday chat-sized models.
- **SYCL** — the capability lane, for Intel Arc. Handles the trickiest models and does the heavy "reading your prompt" part quickly.
- **CPU** — no graphics card needed at all; runs on the processor. Slower, but it always works.
- **Kaimera** — AdonisLLM's own hybrid engine: it uses Vulkan and SYCL together on a single card, one copy of the model shared between them, each lane doing the part it's best at. It's verified and on by default on Intel Arc.

When you pick "auto," it checks what the model needs, makes sure it fits in the card's memory, and tells you the reason for its choice. If one way fails, it falls back to another and says so.

Rule of thumb for a newcomer: leave it on auto. Only reach for a specific engine if you're curious or chasing the last bit of speed.
