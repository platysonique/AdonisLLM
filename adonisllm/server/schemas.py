"""OpenAI-compatible request/response schemas (superset).

snake_case wire fields exactly as OpenAI/llama.cpp spell them, plus the full
llama.cpp sampler surface as first-class optional fields (min_p, dry_*, xtc_*,
mirostat, samplers, grammar, json_schema) — the knobs LM Studio/Ollama hide.
Namespaced extensions use the `x_adonis_` prefix so no OpenAI client breaks.
"""
from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..engines.base import (
    ChatMessage,
    GenerationRequest,
    SamplingParams,
    Workload,
)


class _SamplerSurface(BaseModel):
    """Every sampling knob both endpoints share.

    Defined once so /v1/completions and /v1/chat/completions can never drift
    apart on what they accept — the drift is exactly how a knob ends up
    silently ignored on one route.
    """
    model: str
    # --- standard OpenAI sampling ---
    temperature: float = 0.8
    top_p: float = 0.95
    n: int = 1
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict[str, float] | None = None
    seed: int = -1
    user: str | None = None
    # --- extended llama.cpp sampler surface (the differentiators) ---
    top_k: int = 40
    min_p: float = 0.05
    typical_p: float = 1.0
    top_n_sigma: float = -1.0
    dynatemp_range: float = 0.0
    dynatemp_exponent: float = 1.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    penalize_newline: bool = False
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = -1
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    grammar: str | None = None
    json_schema: dict[str, Any] | None = None
    samplers: list[str] | None = None
    # --- AdonisLLM native ---
    x_adonis_workload: Literal["latency", "throughput", "balanced"] = "latency"
    x_adonis_speculative: bool = False
    x_adonis_autoload: bool = False   # opt-in JIT load; default: explicit load only
    x_adonis_project: str | None = None  # project whose refs expand [[names]]
    x_adonis_store: str | None = None    # memory store to recall from / record to ("none" = off)
    # THE CONVERSATION BOUNDARY, DECLARED. The server holds no conversation and
    # cannot see where one ends, so the client says so -- once, on the first
    # request of a fresh thread. It drops the condensed note for that engine and
    # nothing else. It is DECLARED rather than read off the raw body because an
    # undeclared field is silently dropped: MEASURED 2026-09-22, a request
    # carrying an unknown key returned HTTP 200 with a normal answer and the key
    # simply gone -- a client would mark a new conversation, see success, and
    # keep the stale note forever. Never inferred from content, time, or a
    # changed system prompt (operator spec: explicit only).
    x_adonis_new_conversation: bool = False
    # Per-request opt OUT of the host tools. Nothing is removed from the server:
    # the tools stay available to every other caller and to this one on its next
    # message. It exists because attaching ~44 tool schemas costs a slow model a
    # long silent think on turns that plainly need no tools -- a client that
    # knows this turn is just prose can say so and get answered immediately.

    def _sampling(self, max_tokens: int | None) -> SamplingParams:
        # Runaway guard: applies ONLY when the request omits max_tokens (the
        # runaway case). An explicit max_tokens is always honoured — never
        # clamped — so the full context window is always reachable on request.
        from ..config import get_settings
        _cap = get_settings().max_output_tokens
        if max_tokens is None and _cap and _cap > 0:
            max_tokens = _cap
        stop = ([self.stop] if isinstance(self.stop, str) else self.stop) or []
        # OpenAI logit_bias keys are token-id strings; ignore non-numeric keys
        # rather than 500 on a malformed client payload.
        lb = {int(k): v for k, v in (self.logit_bias or {}).items()
              if str(k).lstrip("-").isdigit()}
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=self.temperature,
            dynatemp_range=self.dynatemp_range,
            dynatemp_exponent=self.dynatemp_exponent,
            top_k=self.top_k, top_p=self.top_p, min_p=self.min_p,
            top_n_sigma=self.top_n_sigma, typical_p=self.typical_p,
            repeat_penalty=self.repeat_penalty, repeat_last_n=self.repeat_last_n,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            penalize_newline=self.penalize_newline,
            dry_multiplier=self.dry_multiplier, dry_base=self.dry_base,
            dry_allowed_length=self.dry_allowed_length,
            dry_penalty_last_n=self.dry_penalty_last_n,
            xtc_probability=self.xtc_probability, xtc_threshold=self.xtc_threshold,
            mirostat=self.mirostat, mirostat_tau=self.mirostat_tau,
            mirostat_eta=self.mirostat_eta, seed=self.seed, stop=stop,
            logit_bias=lb, samplers=self.samplers or [],
        )


class ChatCompletionRequest(_SamplerSurface):
    messages: list[dict[str, Any]]
    max_completion_tokens: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool = True
    response_format: dict[str, Any] | None = None

    def to_generation_request(self) -> GenerationRequest:
        sp = self._sampling(self.max_completion_tokens or self.max_tokens)
        msgs = [
            ChatMessage(
                role=m.get("role", "user"), content=m.get("content", ""),
                name=m.get("name"), tool_call_id=m.get("tool_call_id"),
                tool_calls=m.get("tool_calls"),
            )
            for m in self.messages
        ]
        return GenerationRequest(
            model=self.model, messages=msgs, sampling=sp,
            tools=self.tools, tool_choice=self.tool_choice,
            grammar=self.grammar, json_schema=self.json_schema,
            response_format=self.response_format,
            logprobs=self.logprobs, top_logprobs=self.top_logprobs,
            stream=self.stream, speculative=self.x_adonis_speculative,
            workload=Workload(self.x_adonis_workload),
        )


class CompletionRequest(_SamplerSurface):
    """Legacy /v1/completions — raw prompt, NO chat template applied.

    `echo`, `suffix` and `best_of` are refused rather than accepted-and-
    ignored: llama.cpp documents them as unsupported, and silently dropping a
    parameter a caller set is how you get a wrong answer that looks right.
    """
    prompt: str | list[str]
    # legacy completions spells logprobs as a COUNT, not a bool
    logprobs: int | None = None
    echo: bool = False
    suffix: str | None = None
    best_of: int | None = None

    def unsupported(self) -> list[str]:
        """Params we must refuse. Mirrors llama.cpp's own stated contract
        (server-common.cpp: 'Only no echo is supported'; unsupported_params
        = {best_of, suffix})."""
        bad = []
        if self.echo:
            bad.append("echo")
        if self.suffix is not None:
            bad.append("suffix")
        if self.best_of is not None:
            bad.append("best_of")
        return bad

    def to_generation_request(self) -> GenerationRequest:
        # A list prompt is OpenAI's batch form; we serve the first and say so
        # rather than pretending to have batched.
        prompt = self.prompt if isinstance(self.prompt, str) else self.prompt[0]
        return GenerationRequest(
            model=self.model, messages=[], prompt=prompt,
            sampling=self._sampling(self.max_tokens),
            grammar=self.grammar, json_schema=self.json_schema,
            logprobs=bool(self.logprobs), top_logprobs=self.logprobs,
            stream=self.stream, speculative=self.x_adonis_speculative,
            workload=Workload(self.x_adonis_workload),
        )


class TokenizeRequest(BaseModel):
    model: str
    content: str


class DetokenizeRequest(BaseModel):
    model: str
    tokens: list[int]


class PromptSave(BaseModel):
    name: str
    text: str


class BindingSet(BaseModel):
    # The project belongs to the NICKNAME (operator law 2026-09-10), so one
    # model can hold several roles at once. `model_id` is kept only so clients
    # written before that change keep working — it is read as the nickname.
    nickname: str | None = None
    model_id: str | None = None   # legacy spelling of `nickname`
    project: str | None = None    # None/absent = unbind (the none law)

    @property
    def target(self) -> str:
        return (self.nickname or self.model_id or "").strip()


class StoreCreate(BaseModel):
    name: str


class StoreBindingSet(BaseModel):
    # A memory store belongs to a NAME (nickname or model id), like a project:
    # the name carries the role, the role carries its memories. None = unbind.
    name: str
    store: str | None = None


class MemoryAdd(BaseModel):
    text: str
    tags: list[str] | None = None


class StoreSettingsPatch(BaseModel):
    recall: int | None = None          # how many newest memories every turn gets
    recall_chars: int | None = None    # the block's size cap, oldest trimmed first
    record: bool | None = None         # write each turn into the store


class ProjectCreate(BaseModel):
    name: str


class SystemSave(BaseModel):
    text: str


class RefSave(BaseModel):
    name: str
    content: str
    # The one-line description that rides beside the link (stored as the ref's
    # first line, which is what the model's manifest already reads).
    definition: str | None = None
    # The node this ref hangs off: "SYSTEM", or another ref's name. Operator
    # spec 2026-09-19 -- a ref attaches where it was created from, NOT always
    # back to the system prompt. None = save the ref, link nothing.
    parent: str | None = None


class RefMove(BaseModel):
    # Where to hang the ref instead: "SYSTEM", or another ref's name. It is
    # unlinked from wherever it sits now and linked in under this one, keeping
    # its definition -- so a web can be rearranged without losing a wire.
    to_parent: str = ""


class ExpandPreview(BaseModel):
    text: str


class RerankRequest(BaseModel):
    """Cohere/Jina rerank convention (llama-server speaks the same)."""
    model: str
    query: str
    documents: list[str]
    top_n: int | None = None


class EmbeddingsRequest(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = None
    user: str | None = None


class DownloadRequest(BaseModel):
    repo_id: str
    filename: str | None = None


def now() -> int:
    return int(time.time())


def model_card(model_id: str, extra: dict | None = None) -> dict:
    card = {"id": model_id, "object": "model", "created": now(), "owned_by": "adonisllm"}
    if extra:
        card.update(extra)
    return card
