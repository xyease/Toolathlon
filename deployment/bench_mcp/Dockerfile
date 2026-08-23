ARG TOOLATHLON_BASE_IMAGE=lockon0927/toolathlon-task-image:1016beta
FROM ${TOOLATHLON_BASE_IMAGE}

USER root
WORKDIR /workspace

# MCP-Bench servers run from source. The generated YAML uses this stable path.
COPY third_party/mcp-bench/mcp_servers /opt/bench_mcp/mcp-bench/mcp_servers
COPY configs/bench_mcp_servers /workspace/configs/bench_mcp_servers
COPY scripts/bench_mcp /workspace/scripts/bench_mcp
COPY deployment/bench_mcp/deployment_manifest.json /workspace/deployment/bench_mcp/deployment_manifest.json

# The vendored Met Museum server imports `node:process`, but its package.json
# omits the Node declarations required by TypeScript. Keep the compatibility fix
# in this derived image rather than modifying the pinned benchmark submodule.
RUN npm --prefix /opt/bench_mcp/mcp-bench/mcp_servers/metmuseum-mcp \
      install --save-dev --save-exact @types/node@22.13.14 \
    && sed -i '/"compilerOptions": {/a\    "types": ["node"],' \
      /opt/bench_mcp/mcp-bench/mcp_servers/metmuseum-mcp/tsconfig.json

# MCP-Bench's installer expects sudo even during a root Docker build. Remove only
# that wrapper inside the image, then reuse upstream's per-server install/build logic.
# Its lockfile projects otherwise select the newest Python (currently 3.14), while
# several pinned scientific wheels only support up to 3.13. Make those `uv sync`
# installs use 3.13 and fail the image build instead of hiding a failed sync behind
# an upstream warning. Non-lockfile Python servers still install into Toolathlon's
# active Python 3.12 venv.
RUN uv python install 3.13 \
    && sed -i 's/sudo -E //g; s/sudo //g' /opt/bench_mcp/mcp-bench/mcp_servers/install.sh \
    && sed -i 's#uv sync 2>/dev/null || log_warning "uv sync failed for \$server"#UV_PYTHON=3.13 uv sync#' \
       /opt/bench_mcp/mcp-bench/mcp_servers/install.sh \
    && VIRTUAL_ENV=/workspace/.venv PATH=/workspace/.venv/bin:${PATH} \
       bash /opt/bench_mcp/mcp-bench/mcp_servers/install.sh

# MCP Atlas package servers, kept version-for-version with its benchmark image.
COPY third_party/mcp-atlas/services/agent-environment/dev_scripts/install_mcp_packages.sh /tmp/install_atlas_mcp_packages.sh
COPY deployment/bench_mcp/atlas-constraints.txt /tmp/atlas-constraints.txt
# Atlas was published before Python 3.14 and its tool set now has a narrow common
# interpreter range: osm-mcp-server 0.1.1 requires >=3.13, while the PyO3 pinned
# through mcp-server-twelve-data only supports <=3.13. Scope the override to tool
# installation so Toolathlon itself continues to use its project Python 3.12.
# The constraints file also prevents old Atlas servers from resolving the
# incompatible MCP SDK 2.x through their open transitive dependencies.
RUN UV_PYTHON=3.13 UV_CONSTRAINT=/tmp/atlas-constraints.txt \
       bash /tmp/install_atlas_mcp_packages.sh \
    && rm /tmp/install_atlas_mcp_packages.sh /tmp/atlas-constraints.txt

# MCPMark representatives not already guaranteed by the Atlas layer.
RUN npm install -g \
      @notionhq/notion-mcp-server@1.9.1 \
      @playwright/mcp@0.0.68 \
      @insforge/mcp@dev \
    && uv tool install --python 3.13 --with 'mcp>=1.9,<2' 'postgres-mcp==0.3.0'

# Writable state roots are created per rollout by the preparation helper. GitHub's
# MCPMark server remains a nested pinned container and uses the mounted runtime socket.
RUN mkdir -p /opt/bench_mcp /workspace/configs/bench_mcp_servers

# The published task image contains Toolathlon's dependencies but not necessarily
# its Python source tree. Schema discovery imports MCPServerManager from `utils`.
# Keep this late in the Dockerfile so source-only changes do not invalidate the
# expensive benchmark server installation layers.
COPY utils /workspace/utils

WORKDIR /workspace
