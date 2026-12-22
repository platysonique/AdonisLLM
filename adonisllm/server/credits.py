"""About & credits — the open-source software AdonisLLM is built on.

His order: "an about section in the app that credits the open-source software we use."
Licences are read from the INSTALLED package metadata at runtime, not a hand-kept
table, so the credit is always accurate for whatever is actually on the machine — which
matters because this ships to other people. Engine backends (llama.cpp, OpenVINO, vLLM)
are not Python packages; they are credited from a small, stable upstream list.
"""
from __future__ import annotations

from importlib import metadata as _md

# The runtime deps we credit (kept in step with requirements.txt). Each one's version
# and licence are read live from its installed metadata below.
_DEPS = ["fastapi", "uvicorn", "pydantic", "pydantic-settings", "huggingface-hub",
         "httpx", "sse-starlette", "python-multipart", "jinja2", "rich", "psutil",
         "setproctitle", "segno"]

# Engine backends AdonisLLM drives but does not vendor — credited by their upstreams.
_ENGINES = [
    {"name": "llama.cpp", "license": "MIT", "what": "the SYCL, Vulkan and CPU inference engines"},
    {"name": "OpenVINO (Intel)", "license": "Apache-2.0", "what": "the OpenVINO inference path"},
    {"name": "vLLM", "license": "Apache-2.0", "what": "the vLLM XPU inference path"},
]


def _license_of(name: str) -> str:
    """Read a package's licence from its metadata: the License field if it is short and
    real, otherwise the OSI classifier. Falls back to 'see package' rather than guess."""
    try:
        meta = _md.metadata(name)
    except _md.PackageNotFoundError:
        return "not installed"
    expr = (meta.get("License-Expression") or "").strip()   # PEP 639, newer packages
    if expr:
        return expr
    lic = (meta.get("License") or "").strip()
    if lic and len(lic) < 40 and "\n" not in lic:
        return lic
    for c in meta.get_all("Classifier") or []:
        if c.startswith("License :: OSI Approved :: "):
            return c.rsplit("::", 1)[-1].strip()      # no regex (house law)
    return lic.split("\n", 1)[0][:40] if lic else "see package"


def _url_of(meta) -> str:
    home = (meta.get("Home-page") or "").strip()
    if home:
        return home
    for line in meta.get_all("Project-URL") or []:        # "Label, https://..."
        if "," in line:
            return line.split(",", 1)[1].strip()
    return ""


def python_deps() -> list[dict]:
    out = []
    for name in _DEPS:
        try:
            meta = _md.metadata(name)
        except _md.PackageNotFoundError:
            out.append({"name": name, "version": None, "license": "not installed",
                        "summary": "", "url": ""})
            continue
        out.append({"name": name, "version": meta.get("Version"),
                    "license": _license_of(name),
                    "summary": (meta.get("Summary") or "").strip(),
                    "url": _url_of(meta)})
    return out


def about() -> dict:
    """Everything the About section shows."""
    try:
        app_ver = _md.version("adonisllm")
    except Exception:
        app_ver = None
    return {
        "app": "AdonisLLM",
        "app_version": app_ver,
        "made_by": "Built by an Intel/Linux enthusiast, for an underserved community.",
        "crypto": "Encryption uses the system OpenSSL — no bundled crypto library.",
        "deps": python_deps(),
        "engines": _ENGINES,
        "note": "All bundled Python dependencies are under permissive licences "
                "(MIT / BSD / Apache / OFL). Thank you to everyone who wrote them.",
    }
