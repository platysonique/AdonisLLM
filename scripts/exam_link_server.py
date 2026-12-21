"""The test over a link, served by its own small process (brain/exam_link.py has the why and the how).

    .venv/bin/python scripts/exam_link_server.py [port]      # 11501 unless given; this machine only

It loads no model and does not talk to the model server. Stopping it loses nothing: every reply is on file
in run/exams/, and the next start picks each unfinished test up where it stopped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn                                    # noqa: E402
from fastapi import FastAPI                       # noqa: E402

from adonisllm.brain import exam_link             # noqa: E402

app = FastAPI(title="AdonisLLM: the test over a link")
exam_link.mount(app)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else exam_link.PORT,
                log_level="warning")
