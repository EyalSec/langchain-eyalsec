"""The examples in ``examples/`` run, and stop what they say they stop."""

import importlib.util
import pathlib

from langchain_core.messages import ToolMessage

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shell_tool_agent(capsys):
    out = load("shell_tool_agent").main()
    assert out["ran"] is False
    blocked = out["guard"].blocked
    assert [(e.tool, e.category) for e in blocked] == [("terminal", "command")]
    tool_msgs = [m for m in out["result"]["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "success" and tool_msgs[1].status == "error"
    assert "[guard] tool=terminal command" in capsys.readouterr().err


def test_python_repl_agent(capsys):
    out = load("python_repl_agent").main()
    guard = out["guard"]
    assert [(e.category, e.blocked) for e in guard.blocked] == [("network", True), ("command", True)]
    tool_msgs = [m for m in out["result"]["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].content.strip() == "42"
    assert [m.status for m in tool_msgs] == ["success", "error", "error"]
    assert "169.254.169.254" in guard.blocked[0].detail
