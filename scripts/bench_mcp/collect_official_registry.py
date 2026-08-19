#!/usr/bin/env python3
"""Record official MCP Registry search results for Toolathlon capability gaps.

The output is discovery metadata only. Registry presence is not a security or quality
endorsement, and entries are not added to the deployable registry automatically.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
API = "https://registry.modelcontextprotocol.io/v0.1/servers"

# The 27 Toolathlon configs not represented by the three-benchmark exact-upstream set.
QUERIES = {
    "12306": "12306", "arxiv-latex-mcp": "arxiv", "arxiv_local": "arxiv",
    "canvas": "canvas", "emails": "emails", "excel": "excel", "github": "github",
    "google-cloud": "google-cloud", "google_calendar": "calendar",
    "google_forms": "forms", "google_sheet": "sheets", "howtocook": "howtocook",
    "huggingface": "huggingface", "k8s": "kubernetes", "notion_official": "notion",
    "npx-fetch": "fetch", "pdf-tools": "pdf", "playwright_with_chunk": "playwright",
    "pptx": "powerpoint", "scholarly_search": "scholarly", "snowflake": "snowflake",
    "wandb": "wandb", "woocommerce": "woocommerce", "word": "word",
    "yahoo-finance": "yahoo-finance", "youtube": "youtube",
    "youtube_transcript": "youtube",
}


def fetch(term: str, cache_dir: Path | None) -> dict[str, Any]:
    if cache_dir:
        return json.loads((cache_dir / f"mcp_registry_{term}.json").read_text())
    query = urllib.parse.urlencode({"search": term, "version": "latest", "limit": 100})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "ToolathlonRollout/registry-intake"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def words(value: str) -> set[str]:
    return {x for x in re.split(r"[^a-z0-9]+", value.lower()) if len(x) > 2}


def rank(server: dict[str, Any], capability: str, term: str) -> tuple[int, str]:
    haystack = " ".join([server.get("name", ""), server.get("title", ""), server.get("description", "")])
    package_ids = " ".join(x.get("identifier", "") for x in server.get("packages", []))
    overlap = len(words(capability + " " + term) & words(haystack + " " + package_ids))
    exact_bonus = 10 if term.lower() in (server.get("name", "") + " " + package_ids).lower() else 0
    return (exact_bonus + overlap, server.get("name", ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/bench_mcp/official_registry_search.json")
    parser.add_argument("--candidates", type=Path, default=ROOT / "artifacts/bench_mcp/official_registry_candidates.json")
    parser.add_argument("--cache-dir", type=Path, help="Read mcp_registry_<term>.json snapshots instead of network")
    args = parser.parse_args()
    by_term: dict[str, dict[str, Any]] = {}
    for term in sorted(set(QUERIES.values())):
        by_term[term] = fetch(term, args.cache_dir)

    entries: dict[tuple[str, str], dict[str, Any]] = {}
    capability_results: dict[str, Any] = {}
    for capability, term in QUERIES.items():
        rows = by_term[term].get("servers", [])
        names = []
        for row in rows:
            server = row.get("server", row)
            key = (server["name"], server.get("version", ""))
            if key not in entries:
                entries[key] = {"server": server, "official_meta": row.get("_meta", {}), "matched_queries": [], "mapped_capabilities": []}
            entries[key]["matched_queries"].append(term)
            entries[key]["mapped_capabilities"].append(capability)
            names.append(server["name"])
        ranked = sorted((row.get("server", row) for row in rows), key=lambda x: rank(x, capability, term), reverse=True)
        capability_results[capability] = {
            "query": term, "hit_count": len(rows),
            "top_candidates": [{"name": x["name"], "version": x.get("version"), "description": x.get("description", ""), "packages": x.get("packages", []), "remotes": x.get("remotes", [])} for x in ranked[:5]],
        }

    timestamp = datetime.now(timezone.utc).isoformat()
    snapshot = {
        "schema_version": 1, "source": "official-mcp-registry", "api": API,
        "collected_at": timestamp, "query_semantics": "case-insensitive name substring",
        "entries": sorted(entries.values(), key=lambda x: (x["server"]["name"], x["server"].get("version", ""))),
    }
    candidates = {
        "schema_version": 1, "source": "official-mcp-registry", "collected_at": timestamp,
        "warning": "Discovery candidates only; manually verify identity, trust, schema, credentials, and sandboxing before deployment.",
        "capabilities": capability_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    args.candidates.write_text(json.dumps(candidates, indent=2, ensure_ascii=False) + "\n")
    found = sum(bool(x["hit_count"]) for x in capability_results.values())
    print(f"Recorded {len(entries)} unique Registry entries; {found}/{len(capability_results)} capabilities have name-search hits")
    print(args.output)
    print(args.candidates)


if __name__ == "__main__":
    main()
