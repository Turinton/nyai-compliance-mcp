"""SSE transport entry point — for web clients / mcp-remote."""
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    from container import setup_container, register_mcp_tools
    from app.interfaces.mcp.dspy.config import ensure_dspy_configured
    from app.interfaces.mcp.transport.sse_transport import MCPSSETransport

    ensure_dspy_configured()

    container = setup_container()
    mcp_server = container.mcp_server()
    n = register_mcp_tools(container, mcp_server)
    logger.info("Registered %d tools — starting SSE server", n)

    host = os.getenv("MCP_SSE_HOST", "0.0.0.0")
    port = int(os.getenv("MCP_SSE_PORT", "8788"))

    transport = MCPSSETransport(mcp_server, host=host, port=port)
    transport.run()


if __name__ == "__main__":
    main()
