# Chat-template library (.jinja)

Drop-in Jinja chat templates for models whose GGUF ships a **missing or broken**
template. Apply per load:

    POST /admin/models/load {"model_id": "...", "chat_template_file": "chatml"}

A bare name resolves to this directory; an absolute path is used as given.
`GET /admin/chat_templates` lists what's here.

`csm_audio_speakerid.jinja` is carried over from the earlier-project estate
(`data/csm_expressiva_hf/`) as the reference **multimodal** template: it takes
speaker-id roles, interleaves text+audio content items, and — the part worth
copying — **validates and raises** on malformed input rather than emitting a
silently wrong prompt. Kept as the model to follow when AdonisLLM grows audio
and vision templates.
