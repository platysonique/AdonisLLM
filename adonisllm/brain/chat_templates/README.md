# Chat-template library (.jinja)

Drop-in Jinja chat templates for models whose GGUF ships a **missing or broken**
template. Apply per load:

    POST /admin/models/load {"model_id": "...", "chat_template_file": "chatml"}

A bare name resolves to this directory; an absolute path is used as given.
`GET /admin/chat_templates` lists them (with `?q=` to filter).

## Contents
- **69 reference templates** vendored from llama.cpp (`models/templates/`, MIT)
  — the canonical per-family templates: DeepSeek R1/V3/V4, Gemma 2/4, Granite
  3/4, Kimi K2/K3, GLM 4.6/4.7, Command-R, Llama, Qwen, Mistral, SmolLM and
  more. These are the ground truth for "how this family expects to be talked
  to" and the fix when a GGUF's embedded template is wrong.
- **`csm_audio_speakerid.jinja`** — from the earlier-project estate; the reference
  *multimodal* template (speaker-id roles, interleaved text+audio) whose
  validation blocks `raise_exception` rather than emit a silently-wrong
  prompt. The pattern to follow for audio/vision templates.
- **`chatml.jinja`** — minimal validating fallback.
