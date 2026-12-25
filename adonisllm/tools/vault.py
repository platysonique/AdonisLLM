"""The starter tool: Vault. The permanent first tool on every shelf."""
TAGS = ["keys"]


def vault(vault=None) -> dict:
    """List the names of the keys and logins this ProSys has in its vault. It never shows a value: a tool
    that needs a key is handed it while it runs."""
    return {"state": vault.state(), "keys": vault.names(),
            "note": "Values are never shown. The person adds keys in the console: ProSys, Tools, Vault."}
