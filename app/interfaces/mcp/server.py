import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from .tools.base_tool import BaseTool, ToolResult
from .genai.query_interpreter import QueryInterpreter
from .genai.safety_guards import SafetyGuards
from .middleware.metrics_collector import MetricsCollector

logger = logging.getLogger(__name__)


@dataclass
class MCPServerConfig:
    name: str = "compliance-mcp"
    version: str = "1.0.0"
    enable_genai: bool = True
    default_mode: str = "with_llm"
    max_concurrent_tools: int = 10


class ComplianceMCPServer:
    def __init__(
        self,
        config: MCPServerConfig,
        tools: Optional[List[BaseTool]] = None,
        query_interpreter: Optional[QueryInterpreter] = None,
        safety_guards: Optional[SafetyGuards] = None,
        metrics_collector: Optional[MetricsCollector] = None,
    ):
        self.config = config
        self.tools: Dict[str, BaseTool] = {}
        self.query_interpreter = query_interpreter
        self.safety_guards = safety_guards
        self.metrics = metrics_collector or MetricsCollector()

        self.server = Server(config.name)
        self._setup_handlers()

        for tool in (tools or []):
            self.register_tool(tool)

    def register_tool(self, tool: BaseTool) -> None:
        self.tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def _setup_handlers(self) -> None:
        @self.server.list_tools()
        async def list_tools() -> List[types.Tool]:
            return [
                types.Tool(
                    name=t.name,
                    description=t.description,
                    inputSchema=t.input_schema,
                )
                for t in self.tools.values()
            ]

        @self.server.call_tool()
        async def call_tool(
            name: str,
            arguments: Dict[str, Any],
        ) -> List[types.TextContent]:
            tool = self.tools.get(name)
            if not tool:
                return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

            mode = arguments.pop("mode", self.config.default_mode)
            self.metrics.record_tool_call(name, mode)
            start = time.time()

            try:
                if self.config.enable_genai and self.query_interpreter and mode == "with_llm":
                    arguments = await self.query_interpreter.enhance(name, arguments)

                result: ToolResult = await tool.execute(arguments, mode=mode)

                if self.config.enable_genai and self.safety_guards:
                    result = await self.safety_guards.validate(name, arguments, result)

                self.metrics.record_tool_duration(name, time.time() - start)
                self.metrics.record_tool_success(name)
                return [types.TextContent(type="text", text=self._format_result(result))]

            except Exception as exc:
                self.metrics.record_tool_error(name, str(exc))
                logger.exception("Tool %s failed", name)
                return [types.TextContent(type="text", text=f"Error: {exc}")]

        @self.server.list_resources()
        async def list_resources():
            return []

    def _format_result(self, result: ToolResult) -> str:
        import json
        lines = []
        if result.summary:
            lines.append(result.summary)
        if result.data:
            lines.append(json.dumps(result.data, indent=2, ensure_ascii=False))
        if result.error:
            lines.append(f"Error: {result.error}")
        return "\n".join(lines) or "(no output)"

    async def run_stdio(self) -> None:
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options(),
            )
