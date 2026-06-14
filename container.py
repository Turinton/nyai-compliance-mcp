import logging
from dependency_injector import containers, providers

from app.interfaces.mcp.server import ComplianceMCPServer, MCPServerConfig
from app.interfaces.mcp.genai.query_interpreter import QueryInterpreter
from app.interfaces.mcp.genai.safety_guards import SafetyGuards
from app.interfaces.mcp.middleware.metrics_collector import MetricsCollector
from app.interfaces.mcp.tools.obligation_tools import CreateObligationsTool
from app.interfaces.mcp.tools.mapping_tools import MapObligationsTool

logger = logging.getLogger(__name__)

# ── Add tool provider names here as tools are implemented ──────────────────────
MCP_TOOL_PROVIDER_NAMES: tuple[str, ...] = (
    "mcp_create_obligations",
    "mcp_map_obligations",
)


class Container(containers.DeclarativeContainer):
    # ── MCP infrastructure ─────────────────────────────────────────────────────
    mcp_server_config = providers.Singleton(MCPServerConfig)
    mcp_metrics_collector = providers.Singleton(MetricsCollector)
    mcp_query_interpreter = providers.Singleton(QueryInterpreter)
    mcp_safety_guards = providers.Singleton(SafetyGuards)

    mcp_server = providers.Singleton(
        ComplianceMCPServer,
        config=mcp_server_config,
        query_interpreter=mcp_query_interpreter,
        safety_guards=mcp_safety_guards,
        metrics_collector=mcp_metrics_collector,
    )

    # ── Tool providers ─────────────────────────────────────────────────────────
    mcp_create_obligations = providers.Singleton(CreateObligationsTool)
    mcp_map_obligations = providers.Singleton(MapObligationsTool)


def register_mcp_tools(container: Container, mcp_server: ComplianceMCPServer) -> int:
    registered = 0
    for attr in MCP_TOOL_PROVIDER_NAMES:
        try:
            mcp_server.register_tool(getattr(container, attr)())
            registered += 1
        except Exception as exc:
            logger.warning("Could not register %s: %s", attr, exc)
    return registered


def setup_container() -> Container:
    container = Container()
    return container
