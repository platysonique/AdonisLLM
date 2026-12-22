"""Engine abstraction for AdonisLLM.

Every inference backend (llama.cpp SYCL/Vulkan, OpenVINO IR, vLLM XPU, ...) is an
`Engine`. The router selects one per (model, workload, hardware). This is the
single seam the rest of the server talks to.

Design borrows an earlier private project's proven pattern: an engine DECLARES its capabilities up
front (`EngineCapabilities`) so the server can gate requests and pick fallbacks
without trial-and-error TypeErrors. Unsupported features surface as explicit
`EngineCapabilityError`, never a silent wrong answer.
"""
from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Workload(str, Enum):
    """What the caller optimizes for — drives router engine choice."""
    LATENCY = "latency"        # single-stream chat: minimize time-to-token
    THROUGHPUT = "throughput"  # many concurrent requests: maximize aggregate tok/s
    BALANCED = "balanced"


@dataclass(frozen=True)
class EngineCapabilities:
    """What an engine can do. Declared, not discovered at call time."""
    chat: bool = True
    completion: bool = True
    stream: bool = True
    embeddings: bool = False
    rerank: bool = False            # (query, docs) relevance scoring
    tools: bool = False
    vision_input: bool = False
    audio_input: bool = False       # transcription
    audio_output: bool = False      # TTS
    image_generation: bool = False
    tokenize: bool = False
    logprobs: bool = False
    grammar: bool = False           # GBNF / structured decode
    json_schema: bool = False       # response_format json_schema
    speculative: bool = False       # draft model / MTP speculative decoding
    continuous_batching: bool = False
    lora: bool = False
    # Arc-relevant knobs the engine honours:
    kv_cache_quant: bool = False
    flash_attention: bool = False

    def missing_for(self, req: "GenerationRequest") -> list[str]:
        """Return the capability names this request needs that we lack."""
        gaps: list[str] = []
        if req.tools and not self.tools:
            gaps.append("tools")
        if req.grammar and not self.grammar:
            gaps.append("grammar")
        if req.json_schema and not self.json_schema:
            gaps.append("json_schema")
        if req.has_images and not self.vision_input:
            gaps.append("vision_input")
        if req.logprobs and not self.logprobs:
            gaps.append("logprobs")
        if req.speculative and not self.speculative:
            gaps.append("speculative")
        return gaps


@dataclass
class SamplingParams:
    """The full knob surface. Engines apply what they support; the router only
    routes to engines whose capabilities cover the *structural* needs (tools,
    grammar, ...). Plain sampling knobs degrade gracefully per engine.

    (Reconciled against the reference-app parameter spec; superset of
    OpenAI + llama.cpp + LM Studio.)
    """
    max_tokens: int | None = None
    temperature: float = 0.8
    # Dynamic temperature (dynatemp): vary temp by per-step entropy.
    dynatemp_range: float = 0.0    # 0 = static temperature
    dynatemp_exponent: float = 1.0
    top_k: int = 40                # 0 = disabled
    top_p: float = 0.95            # 1.0 = disabled
    min_p: float = 0.05
    top_n_sigma: float = -1.0      # keep tokens within N sigma of max logit; <0 = off
    typical_p: float = 1.0         # locally-typical; 1.0 = off
    tfs_z: float = 1.0             # tail-free (legacy; removed upstream, kept for presets)
    # Penalties (all three are distinct)
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalize_newline: bool = False
    # DRY (Don't Repeat Yourself) — llama.cpp PR #6839
    dry_multiplier: float = 0.0    # 0 = off
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = -1   # -1 = whole context
    dry_sequence_breakers: list[str] = field(
        default_factory=lambda: ["\n", ":", "\"", "*"]
    )
    # XTC (Exclude Top Choices) — llama.cpp PR #9742
    xtc_probability: float = 0.0   # 0 = off
    xtc_threshold: float = 0.1
    # Mirostat (targets constant perplexity; overrides top_k/top_p when on)
    mirostat: int = 0              # 0 off, 1 v1, 2 v2
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    # Control
    seed: int = -1
    stop: list[str] = field(default_factory=list)
    logit_bias: dict[int, float] = field(default_factory=dict)
    min_keep: int = 0              # min tokens a truncation sampler must keep
    n_probs: int = 0              # return top-N token logprobs
    ignore_eos: bool = False
    # Ordered sampler chain — order changes results. Empty = engine default.
    samplers: list[str] = field(default_factory=list)


@dataclass
class ChatMessage:
    role: str                      # system | user | assistant | tool
    content: Any                   # str, or list of content parts (text/image_url)
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict] | None = None


@dataclass
class GenerationRequest:
    """One inference request, engine-agnostic."""
    model: str
    messages: list[ChatMessage] = field(default_factory=list)
    prompt: str | None = None      # for /v1/completions
    sampling: SamplingParams = field(default_factory=SamplingParams)
    tools: list[dict] | None = None
    tool_choice: Any = None
    grammar: str | None = None     # GBNF
    json_schema: dict | None = None
    response_format: dict | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    stream: bool = False
    speculative: bool = False      # request MTP/draft speculative decoding
    workload: Workload = Workload.LATENCY
    extra: dict[str, Any] = field(default_factory=dict)  # x_adonis_* passthrough

    @property
    def has_audio(self) -> bool:
        for m in self.messages:
            if isinstance(m.content, list):
                if any(p.get("type") == "input_audio" for p in m.content if isinstance(p, dict)):
                    return True
        return False

    @property
    def has_images(self) -> bool:
        for m in self.messages:
            if isinstance(m.content, list):
                if any(p.get("type") == "image_url" for p in m.content if isinstance(p, dict)):
                    return True
        return False


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class GenerationResult:
    text: str
    reasoning: str = ""            # <think> trace, kept OUT of the answer
    finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    logprobs: Any = None


@dataclass
class StreamDelta:
    """One streamed chunk. `channel` separates final answer from reasoning."""
    text: str = ""
    channel: str = "content"       # content | reasoning | tool
    tool_call: dict | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    logprobs: Any = None           # per-token probabilities when requested


class EngineError(RuntimeError):
    pass


class EngineCapabilityError(EngineError):
    """Raised when a request needs a capability the engine does not declare."""


class Engine(abc.ABC):
    """Base class for all inference backends."""

    name: str = "base"
    last_error: str | None = None   # most recent load/runtime failure, for honest UI
    preread_running: bool = False   # a fold pre-read (or park) is reading on this engine right now
    last_used: float | None = None  # monotonic ts of last inference (eviction hints)

    @property
    def is_loading(self) -> bool:
        """A child is starting up but not yet serving."""
        return False

    async def cancel_load(self) -> bool:
        """Abort an in-flight load. Returns True if something was cancelled."""
        return False

    @abc.abstractmethod
    def capabilities(self) -> EngineCapabilities: ...

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Cheap probe: are this engine's binaries/runtime present on the box?"""

    @abc.abstractmethod
    async def load(self, model_ref: str, **opts: Any) -> None:
        """Bring a model into memory / start the backing process."""

    @abc.abstractmethod
    async def unload(self) -> None: ...

    @property
    @abc.abstractmethod
    def loaded_model(self) -> str | None: ...

    @abc.abstractmethod
    async def generate(self, req: GenerationRequest) -> GenerationResult: ...

    @abc.abstractmethod
    def stream(self, req: GenerationRequest) -> AsyncIterator[StreamDelta]: ...

    async def embed(self, texts: list[str], model_ref: str | None = None) -> list[list[float]]:
        raise EngineCapabilityError(f"{self.name} does not support embeddings")

    async def tokenize(self, text: str) -> list[int]:
        raise EngineCapabilityError(f"{self.name} does not support tokenize")

    async def rerank(self, query: str, documents: list[str],
                     top_n: int | None = None) -> list[dict]:
        raise EngineCapabilityError(f"{self.name} does not support rerank")

    def ensure_supports(self, req: GenerationRequest) -> None:
        gaps = self.capabilities().missing_for(req)
        if gaps:
            raise EngineCapabilityError(
                f"{self.name} lacks required capabilities: {', '.join(gaps)}"
            )

    def vram_used_mb(self) -> int:
        """Real Arc VRAM held by this engine's child(ren); 0 if none alive."""
        return 0

    async def health(self) -> dict[str, Any]:
        return {"engine": self.name, "loaded_model": self.loaded_model,
                "available": self.is_available()}
