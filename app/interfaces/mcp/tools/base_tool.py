from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel


class ToolResult(BaseModel):
    success: bool
    data: Dict[str, Any] = {}
    summary: Optional[str] = None
    sources: list[str] = []
    confidence: Optional[float] = None
    error: Optional[str] = None
    mode_used: str = "no_llm"


class BaseTool(ABC):
    def __init__(
        self,
        name: str,
        description: str,
        category: str,
        supports_llm: bool = True,
    ):
        self.name = name
        self.description = description
        self.category = category
        self.supports_llm = supports_llm

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        pass

    async def execute(
        self,
        arguments: Dict[str, Any],
        mode: str = "with_llm",
    ) -> ToolResult:
        if mode == "no_llm" or not self.supports_llm:
            return await self.execute_no_llm(arguments)
        return await self.execute_with_llm(arguments)

    @abstractmethod
    async def execute_no_llm(self, arguments: Dict[str, Any]) -> ToolResult:
        pass

    async def execute_with_llm(self, arguments: Dict[str, Any]) -> ToolResult:
        return await self.execute_no_llm(arguments)
