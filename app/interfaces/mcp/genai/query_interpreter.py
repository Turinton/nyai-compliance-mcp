import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

try:
    import dspy

    class _ExtractParams(dspy.Signature):
        """Extract structured parameters from a natural language compliance query."""
        tool_name: str = dspy.InputField(desc="Name of the MCP tool being called")
        natural_query: str = dspy.InputField(desc="User natural language query")
        existing_params: str = dspy.InputField(desc="Existing params as JSON string")
        parameters: str = dspy.OutputField(desc="Extracted parameters as JSON string")
        confidence: float = dspy.OutputField(desc="Confidence score 0-1")

    _HAS_DSPY = True
except ImportError:
    _HAS_DSPY = False


class QueryInterpreter:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and _HAS_DSPY
        self._extractor = dspy.Predict(_ExtractParams) if self.enabled else None

    async def enhance(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.enabled or not self._extractor:
            return arguments

        natural_query = arguments.get("natural_query") or arguments.get("query", "")
        if not natural_query:
            return arguments

        try:
            result = self._extractor(
                tool_name=tool_name,
                natural_query=natural_query,
                existing_params=json.dumps(arguments),
            )
            extracted = json.loads(result.parameters)
            return {**arguments, **extracted}
        except Exception as exc:
            logger.warning("QueryInterpreter failed for %s: %s", tool_name, exc)
            return arguments
