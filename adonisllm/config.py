"""AdonisLLM configuration.

Environment-overridable settings (prefix ADONIS_) with sane Arc-first defaults.
Paths resolve relative to the project root so `models/` is the on-disk repo the
downloader fills.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (adonisllm/config.py -> repo root).
ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ADONIS_", env_file=".env", extra="ignore"
    )

    # --- Server ---------------------------------------------------------
    host: str = "127.0.0.1"
    # 11500 chosen to avoid live services on this box:
    #   1234 = LM Studio, 11434 = Ollama, 8766-9024 = Rozi/SeisMEC, 5432 = pg,
    #   3847 = rzbrowse bridge, 5000/8000 = misc.
    port: int = 11500
    api_keys: list[str] = Field(default_factory=list)  # empty = open (localhost)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # --- Paths ----------------------------------------------------------
    models_dir: Path = ROOT / "models"      # HF downloads land here
    cache_dir: Path = ROOT / "cache"
    run_dir: Path = ROOT / "run"            # pid files, engine sockets
    db_path: Path = ROOT / "adonis.db"      # registry + sessions + memory

    # --- Engines --------------------------------------------------------
    # Ordered preference; router narrows by model arch + workload + availability.
    engine_preference: list[str] = Field(
        default_factory=lambda: ["llamacpp_sycl", "llamacpp_vulkan", "openvino_ir", "vllm_xpu"]
    )
    # Paths to external engine binaries (auto-probed if empty).
    llama_server_bin: str = ""              # e.g. ~/llama.cpp/build/bin/llama-server
    # 8192 was smaller than the prompt this server injects itself: a project
    # bound in projects/bindings.json is prepended to every request, and the
    # 'sdnext' project alone is ~21.5k chars (~13k tokens). Every chat call
    # therefore died with "request (13238 tokens) exceeds the available context
    # size (8192 tokens)" no matter how short the user's message was.
    # 32768 clears that with room for an actual conversation. Per-model override
    # still works via the load option opts["ctx"].
    default_ctx: int = 32768
    # Runaway guard — the DEFAULT max_tokens for a request that OMITS it (the
    # only way a generation ran to the full window and hung the -np 1 slot).
    # An explicit max_tokens is ALWAYS honoured, never clamped, so the full
    # context window is always reachable on request. ADONIS_MAX_OUTPUT_TOKENS;
    # 0 disables the guard (unset requests then run to the window).
    max_output_tokens: int = 8192
    # MANAGED CONTEXT: which loaded model writes the condensed note. A serving
    # id, or "" to use the model itself. Kept a server choice because a 0.6B
    # drops the facts (MEASURED 2026-09-22: asked to condense a 3.5k-token tool
    # loop it wrote "found all events" and kept no row, name or address), while
    # a 1.7B-4B holds them -- and the right size depends on the box, not on us.
    condense_with: str = ""
    # Lazy prompt refs: inject a manifest + two navigation tools instead of
    # inlining every [[ref]]. Measured on the 'sdnext' project: 14,158 tokens
    # eager vs 1,452 lazy. Set False to restore full eager expansion.
    lazy_refs: bool = True
    lazy_ref_max_rounds: int = 6        # tool hops allowed before answering
    tool_max_rounds: int = 30           # the same, for a ProSys with shelf tools: real work takes more hops
    # EAGER vs LAZY is decided by the PROJECT'S SIZE against the context the
    # model is actually running (operator rule 2026-09-15). It used to be
    # decided by how many nicknames a model happened to wear -- so adding a
    # second anchor silently doubled the prompt strategy for every turn.
    # A project whose expanded system prompt fits inside this fraction of the
    # loaded window is inlined (paid once, then held in llama.cpp's prompt
    # cache); anything larger stays lazy (a manifest + two tools), because
    # inlining it risks the hard 400 the child returns when the prompt exceeds
    # the window. 0.25 leaves three quarters of the window for the actual
    # conversation.
    eager_prompt_ctx_fraction: float = 0.25
    # One tiny generation right after a load, so the FIRST real message is not
    # the one paying for the cold start (KV cache, sampler, backend first-use
    # compile). Never fatal -- a model that will not warm still serves.
    warmup: bool = True
    warmup_timeout: float = 120.0       # seconds; a slow load still returns
    default_gpu_layers: int = 999           # offload all layers to Arc by default
    # Kaimera runs two llama-server children (SYCL prefill + Vulkan decode), each
    # holding weights in VRAM. Decode keeps the full model (uses default_gpu_layers);
    # the prefill child uses this. Default 999 = full (2 copies). Lower it (e.g. 0)
    # to shrink/eliminate the 2nd copy so a big model fits under Kaimera.
    kaimera_prefill_gpu_layers: int = 999
    # KAIMERA v3 — shared weights: the SYCL prefill child exports its weight
    # VRAM (dma-buf) and the Vulkan decode child imports it as its OWN weight
    # storage — one resident copy instead of two, so Kaimera fits at a model's
    # full context on a 16GB card. ON by default: v3 is the verified Kaimera
    # (gates passed, proven on A770). Set ADONIS_KAIMERA_SHARED_WEIGHTS=0 to
    # fall back to the two-copy path.
    kaimera_shared_weights: bool = True

    # --- Remote machine (optional) ---------------------------------------
    # Run models on another computer's card over SSH. Off until remote_host is
    # set in .env; nothing about any particular machine ships in the code.
    remote_host: str = ""                   # address or hostname; empty = no remote engine
    remote_user: str = ""                   # SSH user; empty = whatever ssh picks
    remote_name: str = "remote"             # what the machine is called in the console and API
    remote_bin: str = "llama.cpp/build/bin/llama-server"   # under ~ on the remote
    remote_models: str = "models/adonis"    # under ~ on the remote
    remote_vulkan_device: str = "0"         # which Vulkan device on the remote
    remote_ubatch: int = 512                # lower (e.g. 128) if an older card times out

    # --- Arc tuning defaults (overridden by dispatch profile at runtime) ---
    oneapi_setvars: str = "/opt/intel/oneapi/setvars.sh"
    oneapi_device_selector: str = "level_zero:gpu"  # pin to the Arc via Level-Zero
    enable_sysman: bool = True              # ZES_ENABLE_SYSMAN=1 for telemetry

    # --- Behaviour ------------------------------------------------------
    log_level: str = "INFO"
    hf_token: str = ""                      # optional, for gated repos

    def ensure_dirs(self) -> None:
        for p in (self.models_dir, self.cache_dir, self.run_dir):
            p.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Process-wide settings singleton (hot-reload replaces it via reload())."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    elif any(f not in _settings.__dict__ for f in Settings.model_fields):
        # A code load without a restart (server/hot.py) keeps this object, and moves it onto the new class
        # only after every module has been run again, so the check is against the class as it is NOW.
        # A setting ADDED by that update is then missing from it (2026-12-25: «'Settings' object has no
        # attribute 'remote_name'», and the load was undone). The new settings are read as a start would
        # read them and filled in here, in place; every setting it already holds stays as it is.
        fresh = Settings()
        for f in Settings.model_fields:
            if f not in _settings.__dict__:
                _settings.__dict__[f] = getattr(fresh, f)
    return _settings


def reload() -> Settings:
    """Force a fresh read (settings hotload)."""
    global _settings
    _settings = None
    return get_settings()
