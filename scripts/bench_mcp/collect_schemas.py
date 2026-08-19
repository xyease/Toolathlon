#!/usr/bin/env python3
"""Launch selected registry servers and persist their MCP tools/list schemas."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER = re.compile(r"\$\{([^}]+)\}")


def expand(value: str, *, workspace: Path) -> str:
    values = dict(os.environ)
    values["MCP_WORKSPACE"] = str(workspace)
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(key)
        return values[key]
    return PLACEHOLDER.sub(replace, value)


def resolved(item: dict[str, Any], workspace: Path) -> tuple[dict[str, Any] | None, list[str]]:
    missing: set[str] = set()
    def one(value: str) -> str:
        try:
            return expand(value, workspace=workspace)
        except KeyError as exc:
            missing.add(str(exc.args[0]))
            return value
    result = dict(item)
    result["args"] = [one(str(x)) for x in item.get("args", [])]
    result["env"] = {key: one(str(value)) for key, value in item.get("env", {}).items()}
    return (None if missing else result), sorted(missing)


def error_text(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        children = "; ".join(error_text(child) for child in exc.exceptions)
        return f"{type(exc).__name__}({children})"
    return f"{type(exc).__name__}: {exc}"


async def collect(item: dict[str, Any], workspace: Path, timeout: float) -> dict[str, Any]:
    server_id = item["id"]
    if item["transport"] != "stdio":
        return {"id": server_id, "status": "skipped", "reason": f"collector currently supports stdio, got {item['transport']}"}
    item, missing = resolved(item, workspace)
    if missing:
        return {"id": server_id, "status": "missing_env", "missing": missing}
    assert item is not None
    params = StdioServerParameters(command=item["command"], args=item["args"],
        cwd=item["cwd"], env={**os.environ, **item["env"]})
    try:
        async with asyncio.timeout(timeout):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    response = await session.list_tools()
                    tools = [tool.model_dump(mode="json", exclude_none=True) for tool in response.tools]
        return {"id": item["id"], "status": "ok", "tool_count": len(tools), "tools": tools}
    except Exception as exc:
        return {"id": item["id"], "status": "error", "error": error_text(exc)}


async def run(args: argparse.Namespace) -> int:
    registry = json.loads(Path(args.registry).read_text())["servers"]
    wanted = set(args.server)
    selected = [x for x in registry if not wanted or x["id"] in wanted]
    unknown = wanted - {x["id"] for x in selected}
    if unknown:
        raise SystemExit("Unknown server ids: " + ", ".join(sorted(unknown)))
    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    results = []
    for item in selected:  # sequential: avoids npm/uv installer races and noisy stdio
        print(f"[{len(results)+1}/{len(selected)}] {item['id']}", flush=True)
        results.append(await collect(item, workspace, args.timeout))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema_version": 1, "servers": results}, indent=2) + "\n")
    ok = sum(x["status"] == "ok" for x in results)
    print(f"Wrote {output}: {ok}/{len(results)} connected")
    return 0 if ok == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=ROOT / "artifacts/bench_mcp/registry.json", type=Path)
    parser.add_argument("--output", default=ROOT / "artifacts/bench_mcp/tool_schemas.json", type=Path)
    parser.add_argument("--workspace", default=ROOT / "tmp/bench_mcp_workspace", type=Path)
    parser.add_argument("--server", action="append", default=[], help="Exact source:name id; repeatable. Empty means all.")
    parser.add_argument("--timeout", type=float, default=60)
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
