"""The starter tool: run a command."""
import subprocess
from pathlib import Path

TAGS = ["system"]


def run_command(command: str, folder: str = "~", seconds: int = 120) -> dict:
    """Run a terminal command on this machine and return what it printed. It can do anything the machine
    can do.

    command: the command, as it would be typed in a terminal
    folder: the folder to run it in; ~ means the home folder
    seconds: stop the command if it is still running after this long
    """
    cwd = Path(folder).expanduser()
    if not cwd.is_dir():
        return {"error": f"there is no folder at {cwd}"}
    try:
        p = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True,
                           timeout=max(1, int(seconds)), errors="replace")
    except subprocess.TimeoutExpired as exc:
        return {"error": f"still running after {seconds} seconds, so it was stopped",
                "printed": (exc.stdout or "")[-6000:] if isinstance(exc.stdout, str) else ""}
    return {"exit_code": p.returncode, "printed": p.stdout[-12000:], "errors": p.stderr[-6000:]}
