"""The starter tool: the date and time."""
from datetime import datetime, timezone

TAGS = ["basics"]


def time_now() -> dict:
    """The current date and time on this machine, with the day of the week and the time zone."""
    now = datetime.now().astimezone()
    return {"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M:%S"), "weekday": now.strftime("%A"),
            "timezone": now.tzname(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
