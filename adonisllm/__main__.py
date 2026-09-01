"""AdonisLLM CLI entry point.

  adonisllm serve [--host H] [--port P]   start the server
  adonisllm hardware                       print Arc hardware detection
  adonisllm models                         list discovered local models
  adonisllm engines                        list engines + availability
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adonisllm", description="Intel Arc-native LLM server.")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="start the server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--reload", action="store_true")

    sub.add_parser("hardware", help="print Arc hardware detection")
    sub.add_parser("models", help="list discovered local models")
    sub.add_parser("engines", help="list engines + availability")

    args = parser.parse_args(argv)

    if args.cmd == "hardware":
        from .models.hardware import detect
        print(json.dumps(detect().to_dict(), indent=2))
        return 0

    if args.cmd == "models":
        from .server.app import _EXTRA_MODEL_PATHS
        from .models import registry
        for m in registry.scan(_EXTRA_MODEL_PATHS):
            fit = "fits" if m.fits_vram else ("TIGHT" if m.fits_vram is False else "?")
            print(f"{m.id:60s} {m.family:10s} {m.quant:10s} "
                  f"{m.size_bytes/1e9:5.1f}GB  {fit}")
        return 0

    if args.cmd == "engines":
        from .engines.router import available_engines
        for e in available_engines():
            print(f"{e['name']:16s} available={e['available']} loaded={e['loaded_model']}")
        return 0

    if args.cmd == "serve":
        try:
            from setproctitle import setproctitle
            setproctitle("adonisllm-server")
        except ImportError:
            pass
        import uvicorn
        from .config import get_settings
        s = get_settings()
        host = args.host or s.host
        port = args.port or s.port
        print(f"AdonisLLM serving on http://{host}:{port}  (docs: /docs)")
        uvicorn.run("adonisllm.server.app:create_app", factory=True,
                    host=host, port=port, reload=args.reload,
                    log_level=s.log_level.lower())
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
