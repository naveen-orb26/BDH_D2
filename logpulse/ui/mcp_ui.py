"""MCP tab: what our MCP server exposes, a live check over a real stdio connection, and every tool call
any MCP client made (runs/mcp_calls.jsonl, written by the server)."""
import asyncio
import json
import sys
import time

import pandas as pd
import streamlit as st

from logpulse.common.config import ROOT
from logpulse.mcp.server import CALL_LOG, server


@st.cache_data
def _tools() -> pd.DataFrame:
    rows = []
    for t in asyncio.run(server.list_tools()):
        props = (t.input_schema or {}).get("properties", {})
        rows.append({"tool": t.name, "inputs": ", ".join(props), "what it returns": t.description.split("\n")[0]})
    return pd.DataFrame(rows)


async def _live_check(ds: str) -> list[dict]:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters
    params = StdioServerParameters(command=sys.executable, args=["-m", "logpulse.mcp.server"], cwd=str(ROOT))
    out = []
    async with Client(params, read_timeout_seconds=120) as c:
        det = await c.call_tool("detect", {"dataset": ds, "top_k": 1})
        first = json.loads(det.content[0].text)
        first = first[0] if isinstance(first, list) else first
        calls = {"profile": {}, "detect": {"top_k": 1}, "explain": {"anomaly_id": first["anomaly_id"]},
                 "get_evidence": {"evidence_id": first["evidence_ids"][0]}, "causal_graph": {"top_k": 3},
                 "predict": {}, "search_runbooks": {"query": "what should I do"}}
        for name, args in calls.items():
            t0 = time.time()
            r = await c.call_tool(name, {"dataset": ds, **args})
            text = r.content[0].text if r.content else ""
            err = getattr(r, "is_error", getattr(r, "isError", False))
            out.append({"tool": name, "result": "✗ error" if err else "✓ answered",
                        "ms": round(1000 * (time.time() - t0)), "chars": len(text), "preview": text[:120]})
    return out


def mcp_tab(ds: str):
    st.caption("MCP (Model Context Protocol) is the standard way for any AI client to use our tools. Our server "
               "`logpulse` runs locally over stdio, is **read-only** (it never re-runs the pipeline) and every tool "
               "takes `dataset`. Our own agents call the same functions directly (`agents/tools.py`); MCP is the "
               "door for outside clients such as Claude Desktop or MCP Inspector.")
    tools = _tools()
    c = st.columns(4)
    c[0].metric("Server", server.name)
    c[1].metric("Tools exposed", len(tools))
    c[2].metric("Transport", "stdio (local)")
    c[3].metric("Access", "read-only")
    st.markdown("#### Tools on the server")
    st.dataframe(tools, hide_index=True, use_container_width=True)

    st.markdown(f"#### Live check on **{ds}**")
    st.caption("Starts the server as a real MCP client would, then calls all 7 tools over the protocol.")
    if st.button("Run live MCP check", type="primary", key=f"mcp_check_{ds}"):
        with st.spinner("Connecting to the MCP server and calling every tool…"):
            try:
                st.session_state[f"mcp_res_{ds}"] = asyncio.run(_live_check(ds))
            except Exception as e:                                  # show the failure, never crash the tab
                st.session_state[f"mcp_res_{ds}"] = [{"tool": "connect", "result": f"✗ {type(e).__name__}: {e}"}]
    res = st.session_state.get(f"mcp_res_{ds}")
    if res:
        ok = all(r["result"].startswith("✓") for r in res)
        (st.success if ok else st.error)(f"{sum(r['result'].startswith('✓') for r in res)} of {len(res)} tools "
                                         "answered over MCP")
        st.dataframe(pd.DataFrame(res), hide_index=True, use_container_width=True)

    st.markdown("#### Clients that connected (call log)")
    st.caption("Each MCP client starts its own server process, so one server PID = one client session. Written by the "
               "server to `runs/mcp_calls.jsonl`.")
    if CALL_LOG.exists():
        log = pd.read_json(CALL_LOG, lines=True)
        sess = (log.groupby("server_pid").agg(first_call=("time", "min"), last_call=("time", "max"),
                                              calls=("tool", "size"), datasets=("dataset", lambda s: ", ".join(sorted(set(map(str, s))))),
                                              errors=("ok", lambda s: int((~s.astype(bool)).sum())))
                .sort_values("last_call", ascending=False).reset_index().rename(columns={"server_pid": "session (PID)"}))
        a, b = st.columns([3, 2])
        a.dataframe(sess.head(15), hide_index=True, use_container_width=True)
        per_tool = log.groupby("tool").agg(calls=("tool", "size"), median_ms=("ms", "median")).reset_index()
        b.dataframe(per_tool, hide_index=True, use_container_width=True)
        with st.expander(f"Last 30 calls (of {len(log):,})"):
            st.dataframe(log.tail(30).iloc[::-1], hide_index=True, use_container_width=True)
    else:
        st.info("No MCP calls yet. Press **Run live MCP check** or connect a client.")

    with st.expander("Connect another client (Claude Desktop / MCP Inspector)"):
        st.code(json.dumps({"mcpServers": {"logpulse": {"command": sys.executable,
                                                        "args": ["-m", "logpulse.mcp.server"], "cwd": str(ROOT)}}},
                           indent=2), language="json")
        st.code(f'npx @modelcontextprotocol/inspector "{sys.executable}" -m logpulse.mcp.server', language=None)
