import asyncio
import json
import logging
import time
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sse_starlette.sse import EventSourceResponse

from app.interfaces.mcp.progress import ProgressReporter

logger = logging.getLogger(__name__)


class MCPSSETransport:
    """FastAPI SSE transport — MCP JSON-RPC 2025-11-25 compatible."""

    def __init__(self, mcp_server, host: str = "0.0.0.0", port: int = 8788):
        self.mcp_server = mcp_server
        self.host = host
        self.port = port
        self.app = self._build_app()

    def _build_app(self) -> FastAPI:
        app = FastAPI(title=self.mcp_server.config.name)

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.get("/")
        async def root():
            return {
                "name": self.mcp_server.config.name,
                "version": self.mcp_server.config.version,
                "tools": list(self.mcp_server.tools.keys()),
            }

        @app.get("/health")
        async def health():
            return {
                "status": "ok",
                "tools": list(self.mcp_server.tools.keys()),
                "metrics": self.mcp_server.metrics.get_metrics(),
            }

        @app.post("/tools/list")
        async def tools_list():
            tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema,
                }
                for t in self.mcp_server.tools.values()
            ]
            return {"tools": tools}

        @app.post("/tools/call")
        async def tools_call(request: Request):
            body = await request.json()
            name = body.get("name")
            arguments = body.get("arguments", {})

            tool = self.mcp_server.tools.get(name)
            if not tool:
                return JSONResponse({"error": f"Unknown tool: {name}"}, status_code=404)

            mode = arguments.pop("mode", self.mcp_server.config.default_mode)
            try:
                result = await tool.execute(arguments, mode=mode)
                return {"success": result.success, "data": result.data, "summary": result.summary}
            except Exception as exc:
                logger.exception("Tool %s failed", name)
                return JSONResponse({"error": str(exc)}, status_code=500)

        @app.post("/sse")
        async def sse_jsonrpc(request: Request):
            body = await request.json()
            method = body.get("method")
            params = body.get("params", {})
            req_id = body.get("id")

            async def stream():
                result = await self._handle_jsonrpc(method, params)
                payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result})
                yield {"data": payload}

            return EventSourceResponse(stream())

        @app.post("/tools/call/stream")
        async def tools_call_stream(request: Request):
            """
            Stream tool execution progress via SSE.

            Request body: {"name": "<tool>", "arguments": {...}}

            Events:
              data: {"type": "progress", "message": "...", "stage": "...", ...}
              data: {"type": "result",   "total_count": N, "obligations": [...]}
              data: {"type": "error",    "message": "..."}
            """
            body = await request.json()
            name = body.get("name")
            arguments = dict(body.get("arguments", {}))

            tool = self.mcp_server.tools.get(name)
            if not tool:
                async def _err():
                    yield {"data": json.dumps({"type": "error", "message": f"Unknown tool: {name}"})}
                return EventSourceResponse(_err())

            loop = asyncio.get_event_loop()
            reporter = ProgressReporter(loop)

            async def run_tool():
                try:
                    result = await asyncio.to_thread(
                        _run_tool_sync, tool, arguments, reporter
                    )
                    reporter.finish(result.data)
                except Exception as exc:
                    logger.exception("Streaming tool %s failed", name)
                    reporter.error(str(exc))

            def _run_tool_sync(tool, args, rep):
                import asyncio as _asyncio
                loop2 = _asyncio.new_event_loop()
                try:
                    from app.interfaces.mcp.tools.obligation_tools import CreateObligationsTool
                    if isinstance(tool, CreateObligationsTool):
                        tool._ensure_programs()
                        coro = tool.execute_with_llm(args, reporter=rep)
                    else:
                        coro = tool.execute(args, mode=args.pop("mode", "with_llm"))
                    return loop2.run_until_complete(coro)
                finally:
                    loop2.close()

            async def event_stream():
                # Start the tool in background
                asyncio.create_task(run_tool())
                # Stream progress events
                async for event in reporter:
                    yield {"data": json.dumps(event, ensure_ascii=False)}

            return EventSourceResponse(event_stream())

        @app.post("/ping")
        async def ping():
            return {"pong": True}

        return app

    async def _handle_jsonrpc(self, method: str, params: Dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {
                    "name": self.mcp_server.config.name,
                    "version": self.mcp_server.config.version,
                },
            }
        if method == "tools/list":
            return {
                "tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in self.mcp_server.tools.values()
                ]
            }
        if method == "tools/call":
            name = params.get("name")
            arguments = dict(params.get("arguments", {}))
            tool = self.mcp_server.tools.get(name)
            if not tool:
                return {"error": f"Unknown tool: {name}"}
            mode = arguments.pop("mode", self.mcp_server.config.default_mode)
            result = await tool.execute(arguments, mode=mode)
            return {"content": [{"type": "text", "text": self.mcp_server._format_result(result)}]}
        if method == "ping":
            return {}
        return {"error": f"Unknown method: {method}"}

    def run(self) -> None:
        uvicorn.run(self.app, host=self.host, port=self.port)
