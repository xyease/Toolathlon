#!/usr/bin/env python3
"""Create disposable state expected by imported Atlas-style MCP servers."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    data = workspace / ".bench_mcp_data/repos"
    memory = data / "memory_mcp_server/memories-for-mcp.json"
    code = data / "mcp_code_executor_workspace"
    memory.parent.mkdir(parents=True, exist_ok=True)
    code.mkdir(parents=True, exist_ok=True)
    memory_source = ROOT / "third_party/mcp-atlas/services/agent-environment/data/repos/memory_mcp_server/memories-for-mcp.json"
    code_source = ROOT / "third_party/mcp-atlas/services/agent-environment/data/repos/mcp_code_executor_workspace/pyproject.toml"
    if not memory.exists():
        if memory_source.exists():
            shutil.copy2(memory_source, memory)
        else:
            memory.write_text(json.dumps({"entities": [], "relations": []}) + "\n")
    if code_source.exists() and not (code / "pyproject.toml").exists():
        shutil.copy2(code_source, code / "pyproject.toml")
    print(workspace)


if __name__ == "__main__":
    main()
