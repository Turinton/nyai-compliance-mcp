"""stdio transport entry point — for Claude Desktop / MCP CLI clients."""
import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    from container import setup_container, register_mcp_tools
    from app.interfaces.mcp.dspy.config import ensure_dspy_configured

    ensure_dspy_configured()

    container = setup_container()
    mcp_server = container.mcp_server()
    n = register_mcp_tools(container, mcp_server)
    logger.info("Registered %d tools — starting stdio server", n)

    await mcp_server.run_stdio()


if __name__ == "__main__":
    asyncio.run(main())
