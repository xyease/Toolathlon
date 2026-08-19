#!/usr/bin/env python3
"""Generate Toolathlon configs and an auditable deployment manifest for 62 servers."""

from __future__ import annotations

import json
import re
from pathlib import Path

from export_toolathlon import config

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "artifacts/bench_mcp/registry_deduplicated.json"
CONFIG_DIR = ROOT / "configs/bench_mcp_servers"
MANIFEST = ROOT / "deployment/bench_mcp/deployment_manifest.json"
TOKEN_TEMPLATE = ROOT / "configs/bench_mcp_tokens.example.json"
PLACEHOLDER = re.compile(r"\$\{([^}]+)\}")


def mode(item: dict) -> str:
    if item["transport"] != "stdio":
        return "streamable-http-adapter-required"
    if item["source"] == "mcp-bench":
        return "baked-source"
    command = item.get("command", "")
    return {
        "npx": "baked-npm-package", "uvx": "baked-uv-tool",
        "pipx": "baked-python-tool", "docker": "nested-container",
    }.get(command, "external-command")


def required_tokens(item: dict) -> list[str]:
    found: set[str] = set()
    for value in [*item.get("args", []), *item.get("env", {}).values(), item.get("url", "")]:
        found.update(PLACEHOLDER.findall(str(value)))
    # Constants in Atlas configs are not credentials.
    found -= {"MCP_WORKSPACE"}
    return sorted(found)


def main() -> None:
    servers = json.loads(REGISTRY.read_text())["servers"]
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in CONFIG_DIR.glob("*.yaml"):
        stale.unlink()
    records = []
    all_tokens: set[str] = set()
    for item in servers:
        tokens = required_tokens(item)
        all_tokens.update(tokens)
        record = {
            "id": item["id"], "toolathlon_name": None, "source": item["source"],
            "transport": item["transport"], "deployment_mode": mode(item),
            "required_token_fields": tokens, "config_file": None,
        }
        if item["transport"] == "stdio":
            rendered = config(item)
            path = CONFIG_DIR / (item["id"].replace(":", "__") + ".yaml")
            path.write_text(json.dumps(rendered, indent=2) + "\n")
            record["toolathlon_name"] = rendered["name"]
            record["config_file"] = str(path.relative_to(ROOT))
        records.append(record)
    summary = {}
    for record in records:
        summary[record["deployment_mode"]] = summary.get(record["deployment_mode"], 0) + 1
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "schema_version": 1, "registry": str(REGISTRY.relative_to(ROOT)),
        "config_dir": str(CONFIG_DIR.relative_to(ROOT)), "summary": summary,
        "servers": records,
    }, indent=2) + "\n")
    TOKEN_TEMPLATE.write_text(json.dumps({key: "" for key in sorted(all_tokens)}, indent=2) + "\n")
    print(f"Generated {sum(bool(x['config_file']) for x in records)} Toolathlon configs; {len(records)} manifest entries")
    print(MANIFEST)
    print(TOKEN_TEMPLATE)


if __name__ == "__main__":
    main()
