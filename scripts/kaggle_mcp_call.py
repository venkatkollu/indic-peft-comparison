#!/usr/bin/env python3
"""Call one tool on the Kaggle MCP server through scripts/kaggle_mcp_bridge.py.

Usage:
    python3 scripts/kaggle_mcp_call.py <tool_name> ['<json_args>'] [--timeout 60]

Examples:
    python3 scripts/kaggle_mcp_call.py get_notebook_info \
        '{"request":{"userName":"venkatkolluu","kernelSlug":"05-full-experiment-sweep","hasVersionLabel":false}}'

The token is read by scripts/kaggle_mcp_bridge.py (from ~/.kaggle/access_token
or KAGGLE_API_TOKEN), so it never appears in this command or in the repository.
"""
import json
import os
import queue
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "scripts", "kaggle_mcp_bridge.py")


def main() -> int:
    argv = [a for a in sys.argv[1:]]
    timeout = 60.0
    if "--timeout" in argv:
        i = argv.index("--timeout")
        timeout = float(argv[i + 1])
        del argv[i : i + 2]
    if not argv:
        print(__doc__)
        return 2
    tool = argv[0]
    args = json.loads(argv[1]) if len(argv) > 1 else {}

    proc = subprocess.Popen(
        ["python3", BRIDGE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    lines: "queue.Queue[str]" = queue.Queue()

    def pump(stream):
        for line in stream:
            lines.put(line)

    threading.Thread(target=pump, args=(proc.stdout,), daemon=True).start()
    threading.Thread(target=pump, args=(proc.stderr,), daemon=True).start()

    def send(obj):
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    send({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "kaggle_mcp_call", "version": "1.0"},
        },
    })
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": tool, "arguments": args},
    })

    result = None
    try:
        while True:
            try:
                line = lines.get(timeout=timeout)
            except queue.Empty:
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == 2:
                result = msg
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    if result is None:
        print("No response from Kaggle MCP within %.0fs" % timeout, file=sys.stderr)
        return 1
    if "error" in result:
        print(json.dumps(result["error"], indent=2), file=sys.stderr)
        return 1

    content = result.get("result", {}).get("content", [])
    for item in content:
        if item.get("type") == "text":
            print(item.get("text", ""))
        else:
            print(json.dumps(item)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
