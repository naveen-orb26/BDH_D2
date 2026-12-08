"""MCP smoke test: start the server as a real stdio subprocess, list its tools, call each one on a dataset.
Run: .venv\\Scripts\\python -m logpulse.mcp.client_check [dataset]"""
import asyncio
import json
import sys

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from logpulse.common.config import ROOT


async def main(ds: str) -> int:
    params = StdioServerParameters(command=sys.executable, args=["-m", "logpulse.mcp.server"], cwd=str(ROOT))
    async with Client(params, read_timeout_seconds=300) as c:
        tools = (await c.list_tools()).tools
        print(f"server tools ({len(tools)}):", [t.name for t in tools])
        print("all take dataset:", all("dataset" in (t.input_schema or t.inputSchema)["properties"]
                                       for t in tools) if tools and hasattr(tools[0], "input_schema")
              or hasattr(tools[0], "inputSchema") else "?")
        det = await c.call_tool("detect", {"dataset": ds, "top_k": 1})
        first = json.loads(det.content[0].text)
        first = first[0] if isinstance(first, list) else first
        calls = {"profile": {}, "detect": {"top_k": 1}, "explain": {"anomaly_id": first["anomaly_id"]},
                 "get_evidence": {"evidence_id": first["evidence_ids"][0]}, "causal_graph": {"top_k": 3},
                 "predict": {}, "search_runbooks": {"query": "what should I do"}}
        ok = True
        for name, args in calls.items():
            r = await c.call_tool(name, {"dataset": ds, **args})
            text = r.content[0].text if r.content else ""
            ok &= not r.is_error if hasattr(r, "is_error") else not getattr(r, "isError", False)
            print(f"  {name:15s} -> {len(text):6d} chars  {text[:90]!r}")
        print("OK: all 7 tools answered over MCP" if ok else "FAIL: a tool returned an error")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "openssh")))
