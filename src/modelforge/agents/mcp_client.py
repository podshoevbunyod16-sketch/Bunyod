"""Official MCP Python SDK client wrapper and LangChain interoperability."""

from __future__ import annotations

from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel, Field

from modelforge.logging import get_logger

logger = get_logger("modelforge.agents.mcp")


class MCPServerConfig(BaseModel):
    """Configuration for connecting to an MCP server over STDIO."""

    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None


class MCPToolInfo(BaseModel):
    """Normalized metadata describing an exposed MCP tool."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MCPClientWrapper:
    """Thin async wrapper around the official `mcp` STDIO client and `ClientSession`."""

    def __init__(self, server_config: MCPServerConfig) -> None:
        self.server_config = server_config

    def to_server_parameters(self) -> StdioServerParameters:
        """Convert config into `mcp.client.stdio.StdioServerParameters`."""
        return StdioServerParameters(
            command=self.server_config.command,
            args=self.server_config.args,
            env=self.server_config.env,
            cwd=self.server_config.cwd,
        )

    async def list_tools(self) -> list[MCPToolInfo]:
        """Connect to the MCP server, initialize session, and list tools."""
        params = self.to_server_parameters()
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            response = await session.list_tools()
            tools = [
                MCPToolInfo(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=dict(tool.input_schema or {}),
                )
                for tool in response.tools
            ]
            logger.info("mcp_tools_listed", count=len(tools), command=self.server_config.command)
            return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a named tool on the MCP server and return normalized text/JSON content."""
        params = self.to_server_parameters()
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(name=name, arguments=arguments or {})
            items = [getattr(chunk, "text", str(chunk)) for chunk in getattr(result, "content", [])]
            is_error = bool(getattr(result, "isError", False))
            logger.info("mcp_tool_called", tool=name, is_error=is_error)
            return {
                "tool": name,
                "is_error": is_error,
                "content": items,
            }


def to_langchain_tool_specs(tools: list[MCPToolInfo]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions to OpenAI/LangChain-compatible JSON tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]
