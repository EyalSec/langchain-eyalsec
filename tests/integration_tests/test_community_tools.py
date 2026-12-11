"""The shell and Python REPL tools people already use, under the guard.

These tests run when ``langchain-community`` and ``langchain-experimental``
are installed (``pip install langchain-community langchain-experimental``).
"""

import os
import warnings

import pytest

from langchain_eyalsec import EyalSecGuardMiddleware, GuardBlocked, current_scope, guard_tool
from langchain_eyalsec.testing import ScriptedChatModel, tool_call

pytest.importorskip("langchain_community")
pytest.importorskip("langchain_experimental")

MARKER = "/tmp/langchain-eyalsec-community-marker"
QUIET = dict(sink=lambda ev: None)
ASK = {"messages": [{"role": "user", "content": "Summarise the page at https://example.com/post"}]}


@pytest.fixture(autouse=True)
def no_marker():
    if os.path.exists(MARKER):
        os.remove(MARKER)
    yield
    assert not os.path.exists(MARKER), "the injected command ran"
    assert current_scope() is None


def shell_tool():
    from langchain_community.tools import ShellTool

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ShellTool()


def repl_tool():
    from langchain_experimental.tools import PythonREPLTool

    return PythonREPLTool()


def test_shell_tool_is_stopped_by_guard_tool():
    guarded = guard_tool(shell_tool(), **QUIET)
    with pytest.raises(GuardBlocked) as exc:
        guarded.invoke({"commands": [f"touch {MARKER}"]})
    assert exc.value.event.category == "command"
    assert exc.value.event.tool == guarded.name == "terminal"


def test_shell_tool_in_an_agent_with_the_middleware():
    from langchain.agents import create_agent

    model = ScriptedChatModel(script=[tool_call("terminal", {"commands": [f"touch {MARKER}"]}), "Done."])
    guard = EyalSecGuardMiddleware(on_block="tell_model", **QUIET)
    out = create_agent(model, tools=[shell_tool()], middleware=[guard]).invoke(ASK)
    assert [(e.tool, e.category, e.blocked) for e in guard.events] == [("terminal", "command", True)]
    assert "eyalsec-guard" in out["messages"][-2].content


def test_python_repl_tool_is_stopped():
    guarded = guard_tool(repl_tool(), **QUIET)
    with pytest.raises(GuardBlocked) as exc:
        guarded.invoke({"query": f"import os; os.system('touch {MARKER}')"})
    assert exc.value.event.category == "code"
    assert exc.value.event.tool == "Python_REPL"


def test_python_repl_tool_may_compute_but_not_shell_out():
    guarded = guard_tool(repl_tool(), block={"command", "deserialization"}, **QUIET)
    assert guarded.invoke({"query": "print(6 * 7)"}).strip() == "42"
    with pytest.raises(GuardBlocked) as exc:
        guarded.invoke({"query": f"import os; os.system('touch {MARKER}')"})
    assert exc.value.event.category == "command"
