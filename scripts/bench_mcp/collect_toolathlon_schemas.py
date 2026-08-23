#!/usr/bin/env python3
"""Collect tools/list using Toolathlon's own MCPServerManager and generated YAML."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def dump_tool(tool: Any) -> dict[str, Any]:
    if hasattr(tool, "model_dump"):
        return tool.model_dump(mode="json", exclude_none=True)
    if isinstance(tool, dict):
        return tool
    return {"name": getattr(tool, "name", ""), "description": getattr(tool, "description", ""),
            "inputSchema": getattr(tool, "input_schema", {})}


async def main_async(args: argparse.Namespace) -> int:
    # Imports intentionally happen here so --help works before Toolathlon setup.
    try:
        from utils.mcp.tool_servers import MCPServerManager
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Toolathlon environment is incomplete ({exc}). Copy configs/global_configs_example.py "
            "to configs/global_configs.py and configs/token_key_session_example.py to "
            "configs/token_key_session.py, then run inside the Toolathlon image/venv."
        ) from exc

    manifest = json.loads(args.manifest.read_text())
    token_values = json.loads(args.tokens.read_text()) if args.tokens else {}
    records = {x["id"]: x for x in manifest["servers"] if x["config_file"]}
    aliases = {x["toolathlon_name"]: x["id"] for x in records.values()}
    if args.credential_free:
        requested = [server_id for server_id, record in records.items()
                     if not record["required_token_fields"]]
    else:
        requested = args.server or ([] if not args.all else list(records))
    if not requested:
        raise SystemExit(
            "Provide --server (registry id or Toolathlon name), --credential-free, "
            "or explicitly use --all"
        )
    ids = [aliases.get(value, value) for value in requested]
    unknown = set(ids) - set(records)
    if unknown:
        raise SystemExit("Unknown server ids: " + ", ".join(sorted(unknown)))
    for server_id in ids:
        for key in records[server_id]["required_token_fields"]:
            if not str(token_values.get(key, "")).strip() and os.getenv(key):
                token_values[key] = os.environ[key]

    args.workspace.mkdir(parents=True, exist_ok=True)
    # Prepare state without spawning another process.
    data = args.workspace / ".bench_mcp_data/repos"
    (data / "mcp_code_executor_workspace").mkdir(parents=True, exist_ok=True)
    memory = data / "memory_mcp_server/memories-for-mcp.json"
    memory.parent.mkdir(parents=True, exist_ok=True)
    if not memory.exists():
        memory.write_text('{"entities": [], "relations": []}\n')

    # MCPServerManager eagerly loads every YAML in its directory. Give it only
    # the selected, runnable configs so an empty-token scan does not resolve or
    # warn about unrelated credential templates.
    missing_by_id = {
        server_id: [key for key in records[server_id]["required_token_fields"]
                    if not str(token_values.get(key, os.getenv(key, ""))).strip()]
        for server_id in ids
    }
    selected_config_dir = args.workspace / ".bench_mcp_selected_configs"
    selected_config_dir.mkdir(parents=True, exist_ok=True)
    for stale in selected_config_dir.glob("*.yaml"):
        stale.unlink()
    for server_id in ids:
        if not missing_by_id[server_id]:
            filename = Path(records[server_id]["config_file"]).name
            shutil.copy2(args.config_dir / filename, selected_config_dir / filename)

    results = []
    manager = MCPServerManager(agent_workspace=str(args.workspace),
        config_dir=str(selected_config_dir), debug=args.debug,
        local_token_key_session=token_values)
    for index, server_id in enumerate(ids, 1):
        record = records[server_id]
        name = record["toolathlon_name"]
        missing = missing_by_id[server_id]
        if missing:
            results.append({"id": server_id, "name": name, "status": "missing_token", "missing": missing})
            continue
        print(f"[{index}/{len(ids)}] {server_id} -> {name}", flush=True)
        try:
            await asyncio.wait_for(manager.connect_servers([name], max_connect_retries=0), timeout=args.timeout)
            server = manager.connected_servers[name]
            tools = await asyncio.wait_for(server.list_tools(), timeout=args.timeout)
            results.append({"id": server_id, "name": name, "status": "ok",
                            "tool_count": len(tools), "tools": [dump_tool(x) for x in tools]})
        except Exception as exc:
            results.append({"id": server_id, "name": name, "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"})
        finally:
            await manager.disconnect_servers([name], max_disconnect_retries=0)
    await manager.ensure_all_disconnected(max_cleanup_retries=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "collector": "toolathlon-MCPServerManager", "servers": results}, indent=2) + "\n")
    ok = sum(x["status"] == "ok" for x in results)
    print(f"Wrote {args.output}: {ok}/{len(results)} connected")
    return 0 if ok == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "deployment/bench_mcp/deployment_manifest.json")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs/bench_mcp_servers")
    parser.add_argument("--workspace", type=Path, default=ROOT / "tmp/bench_mcp_tool_list_workspace")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/bench_mcp/tool_schemas_toolathlon.json")
    parser.add_argument("--tokens", type=Path, help="JSON matching configs/bench_mcp_tokens.example.json")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--server", action="append", default=[])
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--credential-free", action="store_true",
                           help="scan only servers with no required token fields")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--debug", action="store_true")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
