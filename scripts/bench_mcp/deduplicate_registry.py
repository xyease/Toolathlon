#!/usr/bin/env python3
"""Create a deployment-oriented deduplicated registry with an audit trail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# These are logical-service duplicates, not necessarily byte-identical builds.
# The representative favors pinned, directly installable, official/newer packages.
GROUPS = [
    {"canonical": "context7", "keep": "mcp-atlas:context7", "drop": ["mcp-bench:Context7"], "reason": "Same Context7 service; Atlas pins @upstash/context7-mcp@1.0.14."},
    {"canonical": "filesystem", "keep": "mcp-atlas:filesystem", "drop": ["mcpmark:filesystem"], "reason": "Same official filesystem server; Atlas pins the newer 2026.7.10 package."},
    {"canonical": "github", "keep": "mcpmark:github", "drop": ["mcp-atlas:github"], "reason": "Same GitHub domain; keep official github-mcp-server:v0.15.0 instead of an unpinned fork URL."},
    {"canonical": "google-maps", "keep": "mcp-atlas:google-maps", "drop": ["mcp-bench:Google Maps"], "reason": "Same Google Maps MCP lineage; Atlas pins the directly installable 0.6.2 package."},
    {"canonical": "met-museum", "keep": "mcp-atlas:met-museum", "drop": ["mcp-bench:Metropolitan Museum"], "reason": "Same Metropolitan Museum service; Atlas pins metmuseum-mcp@0.9.2."},
    {"canonical": "national-parks", "keep": "mcp-atlas:national-parks", "drop": ["mcp-bench:National Parks"], "reason": "Same National Parks server; Atlas pins mcp-server-nationalparks@1.0.1."},
    {"canonical": "notion", "keep": "mcpmark:notion", "drop": ["mcp-atlas:notion"], "reason": "Same official Notion server; keep newer pinned 1.9.1 over 1.8.1."},
    {"canonical": "playwright", "keep": "mcpmark:playwright", "drop": ["mcpmark:playwright_webarena"], "reason": "Registry launch commands and package versions are identical; WebArena is an environment label."},
    {"canonical": "weather-data", "keep": "mcp-atlas:weather-data", "drop": ["mcp-bench:Weather Data"], "reason": "Same weather-mcp-server lineage; Atlas provides the upstream Git URL."},
    {"canonical": "wikipedia", "keep": "mcp-atlas:wikipedia", "drop": ["mcp-bench:Wikipedia"], "reason": "Same wikipedia-mcp implementation; Atlas explicitly pins 2.0.1."},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "artifacts/bench_mcp/registry.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/bench_mcp/registry_deduplicated.json")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/bench_mcp/dedup_report.json")
    args = parser.parse_args()
    payload = json.loads(args.registry.read_text())
    servers = payload["servers"]
    ids = {item["id"] for item in servers}
    referenced = {group["keep"] for group in GROUPS}
    referenced.update(x for group in GROUPS for x in group["drop"])
    missing = referenced - ids
    if missing:
        raise SystemExit("Dedup rules reference missing ids: " + ", ".join(sorted(missing)))
    dropped = {x for group in GROUPS for x in group["drop"]}
    result = [item for item in servers if item["id"] not in dropped]
    output = {
        "schema_version": 1,
        "source_registry": str(args.registry),
        "dedup_policy": "logical service; representative favors pinned/direct/official/newer launch",
        "servers": result,
    }
    report = {
        "original_count": len(servers), "deduplicated_count": len(result),
        "removed_count": len(dropped), "groups": GROUPS,
        "caveat": "Different versions may expose schema differences; retain the original registry for schema-diff experiments.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(servers)} -> {len(result)} servers; removed {len(dropped)} logical duplicates")
    print(args.output)
    print(args.report)


if __name__ == "__main__":
    main()
