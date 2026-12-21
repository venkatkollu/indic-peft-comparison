#!/usr/bin/env python3
"""Minimal stdio <-> HTTP bridge for the Kaggle MCP server.

Freebuff starts this file as a stdio MCP server (see .agents/mcp.json). It
reads JSON-RPC lines on stdin, forwards each message to https://www.kaggle.com/mcp
with the Kaggle bearer token, and writes the server response back to stdout as
one JSON line per message.

The token is read from KAGGLE_API_TOKEN, or from ~/.kaggle/access_token
(written by `kaggle` CLI / Kaggle settings). It is never stored in the repo and
never printed.
"""
import json
import os
import sys
import urllib.error
import urllib.request

ENDPOINT = "https://www.kaggle.com/mcp"


def load_token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if tok:
        return tok
    path = os.path.join(os.path.expanduser("~"), ".kaggle", "access_token")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def post_message(msg: dict, token: str) -> str:
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(msg).encode("utf-8"), method="POST"
    )
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json, text/event-stream")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
        raw = exc.read().decode("utf-8", "replace")
    return ctype, raw


def main() -> int:
    token = load_token()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        try:
            ctype, raw = post_message(msg, token)
        except Exception as exc:  # network failure: answer errors that have an id
            if "id" in msg:
                out = {
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "error": {"code": -32000, "message": str(exc)},
                }
                sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                sys.stdout.flush()
            continue

        payloads = []
        if "text/event-stream" in ctype:
            for ln in raw.splitlines():
                if ln.startswith("data:"):
                    data = ln[5:].strip()
                    if data:
                        payloads.append(data)
        elif raw.strip():
            payloads.append(raw.strip())

        for data in payloads:
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            # Pass through responses and server-initiated requests; drop notifications.
            if "id" in obj or "method" in obj:
                sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
