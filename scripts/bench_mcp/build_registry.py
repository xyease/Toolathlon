#!/usr/bin/env python3
"""Build one launch registry from MCP-Bench, MCP Atlas, and MCPMark.

This reads only public server configuration. It intentionally does not read benchmark
tasks/prompts, Toolathlon tasks, trajectories, or evaluation data.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party"
OUTPUT = ROOT / "artifacts" / "bench_mcp" / "registry.json"


def record(source: str, name: str, *, command: str | None = None,
           args: list[str] | None = None, cwd: Path | None = None,
           env: dict[str, str] | None = None, transport: str = "stdio",
           url: str | None = None, notes: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"{source}:{name}", "source": source, "name": name,
        "transport": transport, "env": env or {},
    }
    if command is not None:
        item.update(command=command, args=args or [], cwd=str(cwd or ROOT))
    if url is not None:
        item["url"] = url
    if notes:
        item["notes"] = notes
    return item


def mcp_bench() -> list[dict[str, Any]]:
    base = VENDOR / "mcp-bench" / "mcp_servers"
    configs = json.loads((base / "commands.json").read_text())
    result = []
    for name, cfg in configs.items():
        parts = shlex.split(cfg["cmd"])
        # MCP-Bench stores every implementation under `mcp_servers/`, but its
        # commands.json uses values such as `../math-mcp`. The benchmark runner
        # explicitly rewrites that prefix back to `mcp_servers/math-mcp`; normal
        # pathlib resolution would incorrectly point outside `mcp_servers/`.
        raw_cwd = str(cfg.get("cwd", "."))
        relative_cwd = raw_cwd.removeprefix("../")
        cwd = (base / relative_cwd).resolve()
        if not cwd.is_relative_to(base.resolve()):
            raise ValueError(f"MCP-Bench cwd escapes mcp_servers: {raw_cwd}")
        env = {key: f"${{{key}}}" for key in cfg.get("env", [])}
        if cfg.get("transport", "stdio") == "http":
            result.append(record("mcp-bench", name, command=parts[0],
                args=parts[1:], cwd=cwd, env=env, transport="http-process",
                url=f"http://127.0.0.1:{cfg['port']}{cfg.get('endpoint', '/mcp')}"))
        else:
            result.append(record("mcp-bench", name, command=parts[0],
                args=parts[1:], cwd=cwd, env=env))
    return result


def atlas() -> list[dict[str, Any]]:
    path = VENDOR / "mcp-atlas/services/agent-environment/src/agent_environment/mcp_server_template.json"
    configs = json.loads(path.read_text())["mcpServers"]
    result = []
    for name, cfg in configs.items():
        env = cfg.get("env", {})
        if isinstance(env, list):
            env = env[0] if env else {}
        command, command_args = cfg["command"], list(cfg.get("args", []))
        notes = "Package versions are pinned by MCP Atlas."
        # These benchmark packages predate the MCP SDK 2.x API. Resolve their
        # otherwise-open transitive MCP dependency inside the compatible 1.x
        # range; calculator also omits the dependency from its own metadata.
        if command == "uvx":
            command_args = [
                "--python", "3.13", "--with", "mcp>=1.9,<2", *command_args,
            ]
            notes += " Runtime pinned to Python 3.13 and MCP SDK >=1.9,<2."
        result.append(record("mcp-atlas", name, command=command,
            args=command_args, cwd=ROOT, env=env, notes=notes))
    return result


def mcpmark() -> list[dict[str, Any]]:
    workspace = "${MCP_WORKSPACE}"
    return [
        record("mcpmark", "notion", command="npx", args=["-y", "@notionhq/notion-mcp-server@1.9.1"],
               env={"OPENAPI_MCP_HEADERS": "${OPENAPI_MCP_HEADERS}"}),
        record("mcpmark", "filesystem", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem@2025.12.18", workspace]),
        record("mcpmark", "playwright", command="npx", args=["-y", "@playwright/mcp@0.0.68", "--headless", "--isolated", "--no-sandbox", "--browser", "chromium", "--viewport-size", "1280,720"]),
        record("mcpmark", "playwright_webarena", command="npx", args=["-y", "@playwright/mcp@0.0.68", "--headless", "--isolated", "--no-sandbox", "--browser", "chromium", "--viewport-size", "1280,720"]),
        record("mcpmark", "postgres", command="pipx", args=["run", "postgres-mcp==0.3.0", "--access-mode=unrestricted"], env={"DATABASE_URI": "${DATABASE_URI}"}),
        record("mcpmark", "insforge", command="npx", args=["-y", "@insforge/mcp@dev"], env={"INSFORGE_API_KEY": "${INSFORGE_API_KEY}", "INSFORGE_BACKEND_URL": "${INSFORGE_BACKEND_URL}"}, notes="Upstream uses @dev; pin before reproducible rollout."),
        record("mcpmark", "github", command="docker", args=["run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "ghcr.io/github/github-mcp-server:v0.15.0"], env={"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_PERSONAL_ACCESS_TOKEN}"}),
        record("mcpmark", "supabase", transport="http", url="${SUPABASE_URL}/mcp", env={"SUPABASE_API_KEY": "${SUPABASE_API_KEY}"}),
    ]


def main() -> None:
    required = [VENDOR / x for x in ("mcp-bench", "mcp-atlas", "mcpmark")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Missing sources; run bootstrap.sh first: " + ", ".join(missing))
    servers = mcp_bench() + atlas() + mcpmark()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"schema_version": 1, "servers": servers}, indent=2) + "\n")
    by_source = {source: sum(s["source"] == source for s in servers)
                 for source in ("mcp-bench", "mcp-atlas", "mcpmark")}
    print(f"Wrote {OUTPUT} ({len(servers)} entries: {by_source})")


if __name__ == "__main__":
    main()
