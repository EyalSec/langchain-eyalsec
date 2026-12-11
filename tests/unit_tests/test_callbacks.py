"""EyalSecGuardCallbackHandler turns the policy on around every tool run."""

import os
import subprocess
from typing import Optional, Type

import pytest
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from langchain_eyalsec import EyalSecGuardCallbackHandler, GuardBlocked, ToolGuard, current_scope


@tool
def terminal(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic."""
    return str(eval(expression))


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
async def aterminal(command: str) -> str:
    """Run a shell command (async tool)."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


@tool
def swallow(command: str) -> str:
    """Run a command and hide every error."""
    try:
        os.system(command)
    except Exception as exc:  # the tool hides the failure from its caller
        return f"error: {exc!r}"
    return "ok"


def handler(**kw):
    kw.setdefault("sink", lambda ev: None)
    return EyalSecGuardCallbackHandler(**kw)


def test_blocks_a_shell_command_and_names_the_tool():
    h = handler()
    with pytest.raises(GuardBlocked):
        terminal.invoke({"command": "cat /etc/passwd"}, config={"callbacks": [h]})
    (ev,) = h.events
    assert (ev.tool, ev.category, ev.blocked) == ("terminal", "command", True)
    assert "cat /etc/passwd" in ev.detail
    assert h.blocked == [ev]
    assert current_scope() is None


def test_blocks_eval_of_model_text():
    h = handler()
    with pytest.raises(GuardBlocked):
        calculator.invoke({"expression": "__import__('os').system('id')"}, config={"callbacks": [h]})
    assert h.events[0].category == "code"
    assert h.events[0].tool == "calculator"


def test_a_safe_tool_runs_and_the_scope_is_closed():
    h = handler()
    assert add.invoke({"a": 2, "b": 3}, config={"callbacks": [h]}) == 5
    assert h.events == []
    assert current_scope() is None
    # outside the tool, the same process is free to start a command
    assert subprocess.run(["echo", "x"], capture_output=True, text=True).stdout == "x\n"


def test_report_only():
    h = handler(block=())
    out = terminal.invoke({"command": "echo hi"}, config={"callbacks": [h]})
    assert out.strip() == "hi"
    assert [(e.tool, e.category, e.blocked) for e in h.events] == [("terminal", "command", False)]


def test_tool_call_id_is_recorded():
    h = handler()
    call = {"name": "terminal", "args": {"command": "id"}, "id": "call_42", "type": "tool_call"}
    with pytest.raises(GuardBlocked):
        terminal.invoke(call, config={"callbacks": [h]})
    assert h.events[0].tool_call_id == "call_42"


async def test_async_invoke_of_a_sync_tool():
    h = handler()
    with pytest.raises(GuardBlocked):
        await terminal.ainvoke({"command": "id"}, config={"callbacks": [h]})
    assert h.events[0].tool == "terminal"
    assert current_scope() is None


async def test_async_tool():
    h = handler()
    with pytest.raises(GuardBlocked):
        await aterminal.ainvoke({"command": "id"}, config={"callbacks": [h]})
    assert h.events[0].tool == "aterminal"
    assert await add.ainvoke({"a": 1, "b": 1}, config={"callbacks": [h]}) == 2
    assert current_scope() is None


def test_a_block_the_tool_swallowed_still_ends_the_call():
    h = handler()
    with pytest.raises(GuardBlocked):
        swallow.invoke({"command": "id"}, config={"callbacks": [h]})
    assert h.blocked and current_scope() is None


def test_class_based_tool():
    class EchoInput(BaseModel):
        text: str

    class Echo(BaseTool):
        name: str = "echo"
        description: str = "Echo through the shell."
        args_schema: Type[BaseModel] = EchoInput

        def _run(self, text: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
            return subprocess.run(f"echo {text}", shell=True, capture_output=True, text=True).stdout

    h = handler()
    with pytest.raises(GuardBlocked):
        Echo().invoke({"text": "hi; id"}, config={"callbacks": [h]})
    assert h.events[0].tool == "echo"


def test_shared_guard_and_argument_check():
    guard = ToolGuard(sink=lambda ev: None)
    h = EyalSecGuardCallbackHandler(guard)
    assert h.guard is guard
    with pytest.raises(TypeError):
        EyalSecGuardCallbackHandler(guard, block={"command"})
