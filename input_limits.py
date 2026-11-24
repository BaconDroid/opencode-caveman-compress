"""Single source of truth for the maximum accepted input length.

The HTTP layer, the MCP layer and the MLM backend must all agree on which
inputs are valid: server.py and mcp_server.py reject with 413 / invalid_params
before calling the backend, while caveman_compress_mlm.py raises
InputTooLongError. One value here keeps that handover consistent.

MAX_INPUT_LENGTH comes from the environment at import time, defaulting to 4096
when it is unset or invalid.
"""

import os

DEFAULT_MAX_INPUT_LENGTH = 4096


def _read_limit() -> int:
    raw = os.environ.get("MAX_INPUT_LENGTH", "").strip()
    if not raw:
        return DEFAULT_MAX_INPUT_LENGTH
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_INPUT_LENGTH
    return value if value > 0 else DEFAULT_MAX_INPUT_LENGTH


MAX_INPUT_LENGTH = _read_limit()
