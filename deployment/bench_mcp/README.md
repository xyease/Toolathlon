# Deploying the 62-server benchmark intake with Toolathlon

This layer reuses Toolathlon's `MCPServerManager` for both schema collection and
rollouts. It does not use Toolathlon evaluation tasks, prompts, trajectories, or
ground truth.

## Architecture

- `registry_deduplicated.json` remains the source of truth (62 records).
- `configs/bench_mcp_servers/` contains 61 Toolathlon YAML configs.
- 22 MCP-Bench servers are copied and built from source in the derived image.
- 38 Atlas/MCPMark package servers are preinstalled in the derived image.
- MCPMark GitHub runs as a pinned nested container through Toolathlon's runtime socket.
- MCPMark Supabase is the one non-stdio entry. It needs a Streamable HTTP adapter;
  the current Toolathlon manager supports stdio and SSE only, so it is recorded in
  the manifest but intentionally has no misleading YAML config.

The generated `deployment_manifest.json` records the mode, Toolathlon name, config
file, and required token fields for every entry.

## Generate the deployment layer

```bash
bash scripts/bench_mcp/bootstrap.sh
python3 scripts/bench_mcp/deduplicate_registry.py
python3 scripts/bench_mcp/prepare_toolathlon_deployment.py
```

## Build the Toolathlon-derived image

```bash
BENCH_MCP_CONTAINER_RUNTIME=docker \
BENCH_MCP_IMAGE=toolathlon-bench-mcp:local \
bash deployment/bench_mcp/build_image.sh
```

The build installs many independent upstream projects and should be treated as an
integration build: retain its log and do not assume all 61 servers are healthy until
the schema smoke test succeeds. Upstream package drift, incompatible Python/Node
requirements, and removed external APIs can still break individual servers.

## Collect tool schemas through Toolathlon

First finish the normal Toolathlon setup (`configs/global_configs.py`,
`configs/token_key_session.py`, credentials, and its Python environment). Copy
`configs/bench_mcp_tokens.example.json` to a private ignored location and fill only
the servers you are testing. Environment variables with the same names are also
accepted.

Inside a container created from `toolathlon-bench-mcp:local` (mount a private token
file and an output directory rather than baking credentials into the image):

```bash
docker run --rm \
  -v "$PWD/configs/bench_mcp_tokens.json:/run/secrets/bench_mcp_tokens.json:ro" \
  -v "$PWD/artifacts/bench_mcp:/workspace/schema_output" \
  toolathlon-bench-mcp:local \
  uv run python scripts/bench_mcp/collect_toolathlon_schemas.py \
    --server mcp-atlas:calculator \
    --server 'mcp-bench:Math MCP' \
    --tokens /run/secrets/bench_mcp_tokens.json \
    --output /workspace/schema_output/tool_schemas_toolathlon.json
```

Use `--all` only for a deliberate full audit. The output is
`artifacts/bench_mcp/tool_schemas_toolathlon.json`, with an `ok`, `missing_token`, or
`error` status per server. Run servers sequentially to avoid uv/npm cache races and
to make failures attributable.

## Roll out synthetic tasks

For generated, non-evaluation tasks:

1. Put each synthetic task in the normal Toolathlon task directory structure.
2. Set its `needed_mcp_servers` to names from `deployment_manifest.json`, for example
   `bench__mcp-atlas__calculator`.
3. Use `deployment/bench_mcp/rollout_eval_config.example.json`, whose
   `server_config_path` is `configs/bench_mcp_servers`.
4. Run the normal containerized harness but pass the derived image as argument 8:

```bash
bash scripts/run_single_containerized.sh \
  synthetic_domain/synthetic_task normal ./dumps_bench_mcp \
  YOUR_CODEX_MODEL unified 100 \
  deployment/bench_mcp/rollout_eval_config.example.json \
  toolathlon-bench-mcp:local
```

Keep one disposable workspace/account/database per rollout for stateful servers.
The harness already copies `configs/` into `/workspace`; MCP-Bench source is available
at the stable `/opt/bench_mcp/mcp-bench/` path baked into the image.
