"""Example 03: Convert MCP tool metadata to LangChain specs and inspect inference request setup."""

from __future__ import annotations

from modelforge.agents import MCPServerConfig, MCPToolInfo, to_langchain_tool_specs
from modelforge.core.inference import InferenceBackendKind, InferenceRequest, OllamaBackend
from modelforge.logging import configure_logging, get_logger


def main() -> None:
    """Demonstrate MCP server config, tool descriptor conversion, and inference payload setup."""
    configure_logging(log_level="INFO", json_logs=False)
    logger = get_logger("examples.inference_and_mcp")

    server_cfg = MCPServerConfig(command="uvx", args=["mcp-server-git", "--repository", "."])
    sample_tools = [
        MCPToolInfo(
            name="git_status",
            description="Inspect repository status via MCP.",
            input_schema={"type": "object", "properties": {}},
        )
    ]
    lc_specs = to_langchain_tool_specs(sample_tools)
    logger.info("mcp_specs_ready", command=server_cfg.command, tools=lc_specs)

    backend = OllamaBackend(base_url="http://127.0.0.1:11434")
    req = InferenceRequest(
        model="llama3.2:latest",
        prompt="Салом! Хулосаи кӯтоҳ дар бораи Душанбе нависед.",
        temperature=0.4,
        max_tokens=128,
    )
    logger.info(
        "inference_request_prepared",
        backend=InferenceBackendKind.OLLAMA.value,
        base_url=backend.base_url,
        model=req.model,
    )


if __name__ == "__main__":
    main()
