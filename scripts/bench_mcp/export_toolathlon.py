#!/usr/bin/env python3
"""Export selected registry entries as Toolathlon MCP YAML configs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VAR = re.compile(r"\$\{([^}]+)\}")


def template(value: str) -> str:
    if value == "${MCP_WORKSPACE}":
        return "${agent_workspace}"
    if value == "/data":
        return "${agent_workspace}"
    if value.startswith("/data/"):
        return "${agent_workspace}/.bench_mcp_data/" + value.removeprefix("/data/")
    return VAR.sub(lambda match: "${token." + match.group(1) + "}", value)


def config(item: dict[str, Any]) -> dict[str, Any]:
    if item["transport"] != "stdio":
        raise ValueError(f"{item['id']}: only stdio can be exported directly")
    if item["source"] == "mcp-bench":
        marker = "/mcp-bench/"
        if marker not in item["cwd"]:
            raise ValueError(f"Unexpected MCP-Bench cwd: {item['cwd']}")
        cwd = "/opt/bench_mcp/mcp-bench/" + item["cwd"].split(marker, 1)[1]
    else:
        cwd = "${agent_workspace}"
    command = item["command"]
    command_args = list(item.get("args", []))
    if command == "docker":
        command = "${podman_or_docker}"
    if command == "pipx" and command_args[:1] == ["run"]:
        command = "uvx"
        command_args = command_args[1:]
    params: dict[str, Any] = {
        "command": command,
        "args": [template(str(arg)) for arg in command_args],
        "cwd": cwd,
    }
    if item.get("env"):
        params["env"] = {key: template(str(value)) for key, value in item["env"].items()}
    safe_name = "bench__" + re.sub(r"[^a-zA-Z0-9_-]+", "_", item["id"].replace(":", "__"))
    return {
        "type": "stdio", "name": safe_name, "params": params,
        "client_session_timeout_seconds": 60, "cache_tools_list": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "artifacts/bench_mcp/registry.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "configs/bench_mcp_servers")
    parser.add_argument("--server", action="append", default=[], help="Exact source:name id; repeatable")
    parser.add_argument("--all-stdio", action="store_true", help="Export every stdio entry")
    args = parser.parse_args()
    servers = json.loads(args.registry.read_text())["servers"]
    by_id = {item["id"]: item for item in servers}
    if args.all_stdio:
        args.server = [item["id"] for item in servers if item["transport"] == "stdio"]
    if not args.server:
        parser.error("provide --server or --all-stdio")
    unknown = set(args.server) - set(by_id)
    if unknown:
        raise SystemExit("Unknown server ids: " + ", ".join(sorted(unknown)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for server_id in args.server:
        output = args.output_dir / (server_id.replace(":", "__") + ".yaml")
        output.write_text(json.dumps(config(by_id[server_id]), indent=2) + "\n")
        print(output)


if __name__ == "__main__":
    main()
