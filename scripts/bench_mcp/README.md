# Public benchmark MCP server intake

This pipeline inventories MCP servers from MCP-Bench, MCP Atlas, and MCPMark
without reading Toolathlon evaluation tasks or using any benchmark task/prompt data.

## 1. Fetch pinned upstream sources and build the registry

```bash
bash scripts/bench_mcp/bootstrap.sh
```

The generated `artifacts/bench_mcp/registry.json` keeps source-qualified IDs such
as `mcp-atlas:filesystem`; do not deduplicate by display name. Different benchmarks
often pin different versions of the same server, which can expose different schemas.

## 2. Collect schemas from safe, credential-free servers first

For a deployment-oriented list with logical duplicates removed:

```bash
python3 scripts/bench_mcp/deduplicate_registry.py
```

This preserves the original registry and writes `registry_deduplicated.json` plus an
auditable `dedup_report.json`. Different versions are grouped only for deployment;
use the original registry when studying schema/version variation.

To record discovery candidates from the official MCP Registry as a separate fourth
source (without adding them to the deployable list):

```bash
python3 scripts/bench_mcp/collect_official_registry.py
```

It writes the complete deduplicated search snapshot to
`official_registry_search.json` and up to five ranked discovery candidates per
Toolathlon capability gap to `official_registry_candidates.json`. Search hits are
not endorsements and must be manually verified before schema collection or rollout.

The collector performs MCP `initialize` followed by `tools/list`; it does not infer
schemas from source code. Package runners may download their pinned dependencies on
first use.

```bash
uv run python scripts/bench_mcp/collect_schemas.py \
  --server mcp-atlas:calculator \
  --server mcpmark:filesystem
```

If the Toolathlon project environment has not been installed, run the collector in
a small isolated client environment instead:

```bash
UV_CACHE_DIR=/tmp/bench_mcp_uv uv run --no-project --with 'mcp>=1.9,<2' \
  python scripts/bench_mcp/collect_schemas.py --server mcp-atlas:calculator
```

Add required secrets only through environment variables. Missing placeholders are
reported as `missing_env`, never written to the output. Treat filesystem, shell,
browser, database, GitHub, and other mutating servers as untrusted processes: run
them in the same per-rollout container boundary as Toolathlon and bind only disposable
workspace/state. Never point imported servers at the repository root or real accounts.

## 3. Integrate with Toolathlon

Toolathlon consumes one YAML file per server from the directory named by
`agent.server_config_path`. Keep imported configs in a separate generated directory
and select them via `needed_mcp_servers`; do not copy all entries into
`configs/mcp_servers`, because that directory is eagerly loaded. Export only the
servers selected for a rollout:

```bash
python3 scripts/bench_mcp/export_toolathlon.py \
  --server mcp-atlas:calculator \
  --server mcpmark:filesystem
```

This writes `configs/bench_mcp_servers/*.yaml`. Point `server_config_path` at that
directory and use the generated `name` values in `needed_mcp_servers`. Environment
placeholders become `${token.VAR_NAME}` and must be supplied in the local token/session
dictionary. MCP-Bench source servers also require `third_party/mcp-bench` to be mounted
at the same absolute path inside the rollout container. HTTP-process servers need a
supervised sidecar and health check before being represented as an SSE/HTTP entry.
