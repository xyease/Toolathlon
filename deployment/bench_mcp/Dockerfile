ARG TOOLATHLON_BASE_IMAGE=lockon0927/toolathlon-task-image:1016beta
FROM ${TOOLATHLON_BASE_IMAGE}

USER root
WORKDIR /workspace

# MCP-Bench servers run from source. The generated YAML uses this stable path.
COPY third_party/mcp-bench/mcp_servers /opt/bench_mcp/mcp-bench/mcp_servers
COPY configs/bench_mcp_servers /workspace/configs/bench_mcp_servers
COPY scripts/bench_mcp /workspace/scripts/bench_mcp
COPY deployment/bench_mcp/deployment_manifest.json /workspace/deployment/bench_mcp/deployment_manifest.json

# MCP-Bench's installer expects sudo even during a root Docker build. Remove only
# that wrapper inside the image, then reuse upstream's per-server install/build logic.
RUN sed -i 's/sudo -E //g; s/sudo //g' /opt/bench_mcp/mcp-bench/mcp_servers/install.sh \
    && VIRTUAL_ENV=/workspace/.venv PATH=/workspace/.venv/bin:${PATH} \
       bash /opt/bench_mcp/mcp-bench/mcp_servers/install.sh

# MCP Atlas package servers, kept version-for-version with its benchmark image.
COPY third_party/mcp-atlas/services/agent-environment/dev_scripts/install_mcp_packages.sh /tmp/install_atlas_mcp_packages.sh
RUN bash /tmp/install_atlas_mcp_packages.sh && rm /tmp/install_atlas_mcp_packages.sh

# MCPMark representatives not already guaranteed by the Atlas layer.
RUN npm install -g \
      @notionhq/notion-mcp-server@1.9.1 \
      @playwright/mcp@0.0.68 \
      @insforge/mcp@dev \
    && uv tool install 'postgres-mcp==0.3.0'

# Writable state roots are created per rollout by the preparation helper. GitHub's
# MCPMark server remains a nested pinned container and uses the mounted runtime socket.
RUN mkdir -p /opt/bench_mcp /workspace/configs/bench_mcp_servers
WORKDIR /workspace
