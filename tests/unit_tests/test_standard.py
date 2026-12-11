"""LangChain's standard tool tests, run against a guarded tool.

A tool made with ``guarded_tool`` is an ordinary LangChain tool: it passes the
same checks as any other.
"""

from typing import Any, Dict

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_eyalsec import guard_tool, guarded_tool


@guarded_tool(sink=lambda ev: None)
def word_count(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


class TestGuardedToolStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> BaseTool:
        return word_count

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"text": "three short words"}


class TestGuardToolCopyStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> BaseTool:
        return guard_tool(word_count, sink=lambda ev: None)

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"text": "three short words"}
