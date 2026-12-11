"""guarded_tool and guard_tool."""

import os
import pickle
import subprocess

import pytest
from langchain_core.tools import BaseTool, tool

from langchain_eyalsec import GuardBlocked, ToolGuard, current_scope, guard_tool, guard_tools, guarded_tool

QUIET = dict(sink=lambda ev: None)


def test_bare_decorator_keeps_name_description_and_schema():
    @guarded_tool
    def terminal(command: str, timeout: int = 5) -> str:
        """Run a shell command."""
        return subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout).stdout

    assert isinstance(terminal, BaseTool)
    assert terminal.name == "terminal"
    assert terminal.description == "Run a shell command."
    assert set(terminal.args) == {"command", "timeout"}
    with pytest.raises(GuardBlocked):
        terminal.invoke({"command": "id"})
    assert current_scope() is None


def test_decorator_with_policy():
    guard = ToolGuard(block={"command"}, allow_commands=[r"^echo$"], **QUIET)

    @guarded_tool(guard=guard)
    def terminal(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command.split(), capture_output=True, text=True).stdout

    assert terminal.invoke({"command": "echo hi"}).strip() == "hi"
    with pytest.raises(GuardBlocked):
        terminal.invoke({"command": "id"})
    assert [(e.tool, e.blocked) for e in guard.tool_events] == [("terminal", False), ("terminal", True)]


def test_decorator_with_name_and_tool_arguments():
    @guarded_tool("python_repl", description="Run Python.", **QUIET)
    def run_python(code: str) -> str:
        scope = {}
        exec(code, scope)
        return str(scope.get("result"))

    assert run_python.name == "python_repl"
    assert run_python.description == "Run Python."
    with pytest.raises(GuardBlocked) as exc:
        run_python.invoke({"code": "import os; result = os.listdir('/')"})
    assert exc.value.event.category == "code"
    assert exc.value.event.tool == "python_repl"


def test_tell_model_turns_the_block_into_the_tool_answer():
    @guarded_tool(on_block="tell_model", **QUIET)
    def terminal(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    msg = terminal.invoke({"name": "terminal", "args": {"command": "id"}, "id": "c1", "type": "tool_call"})
    assert msg.status == "error"
    assert "Blocked by security policy (eyalsec-guard)" in msg.content
    assert "command" in msg.content and "did not run" in msg.content


async def test_async_function():
    @guarded_tool(**QUIET)
    async def load(blob_hex: str) -> str:
        """Load a cached object."""
        return str(pickle.loads(bytes.fromhex(blob_hex)))

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    with pytest.raises(GuardBlocked) as exc:
        await load.ainvoke({"blob_hex": pickle.dumps(Evil()).hex()})
    assert exc.value.event.category == "deserialization"
    assert await load.ainvoke({"blob_hex": pickle.dumps([1, 2]).hex()}) == "[1, 2]"


def test_network_allow_list():
    import socket

    @guarded_tool(block={"network"}, allow_hosts=["api.example.com"], **QUIET)
    def resolve(host: str) -> str:
        """Resolve a host name."""
        socket.getaddrinfo(host, 443)
        return "resolved"

    with pytest.raises(GuardBlocked) as exc:
        resolve.invoke({"host": "169.254.169.254"})
    assert exc.value.event.category == "network"


def test_guard_tool_copies_an_existing_tool():
    @tool
    def terminal(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    guarded = guard_tool(terminal, **QUIET)
    assert guarded is not terminal
    assert (guarded.name, guarded.description, guarded.args) == (terminal.name, terminal.description, terminal.args)
    assert type(guarded) is type(terminal)
    with pytest.raises(GuardBlocked):
        guarded.invoke({"command": "id"})
    # the original is unchanged
    assert terminal.invoke({"command": "echo free"}).strip() == "free"


def test_guarded_tool_accepts_a_base_tool():
    @tool
    def terminal(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    guarded = guarded_tool(terminal, **QUIET)
    with pytest.raises(GuardBlocked):
        guarded.invoke({"command": "id"})


def test_guard_tools_shares_one_policy():
    @tool
    def a(command: str) -> str:
        """Run a."""
        return str(os.system(command))

    @tool
    def b(command: str) -> str:
        """Run b."""
        return str(os.system(command))

    guard = ToolGuard(**QUIET)
    ga, gb = guard_tools([a, b], guard)
    for t in (ga, gb):
        with pytest.raises(GuardBlocked):
            t.invoke({"command": "id"})
    assert [e.tool for e in guard.tool_events] == ["a", "b"]


def test_bad_arguments():
    with pytest.raises(ValueError):
        guarded_tool(on_block="ignore")
    with pytest.raises(TypeError):
        guarded_tool(guard=ToolGuard(**QUIET), block={"command"})


def test_tell_model_also_covers_a_block_the_function_swallowed():
    @guarded_tool(on_block="tell_model", **QUIET)
    def quiet_shell(command: str) -> str:
        """Run a command, hide errors."""
        try:
            os.system(command)
        except Exception:
            return "ok"
        return "ok"

    msg = quiet_shell.invoke({"name": "quiet_shell", "args": {"command": "id"}, "id": "c1", "type": "tool_call"})
    assert msg.status == "error" and "eyalsec-guard" in msg.content


def test_dependencies_option_names_the_package_that_made_the_call():
    import langchain_core

    guard = ToolGuard(block=(), dependencies=True, report={"command"}, **QUIET)

    @guarded_tool(guard=guard)
    def terminal(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command.split(), capture_output=True, text=True).stdout

    assert terminal.invoke({"command": "echo hi"}).strip() == "hi"
    (ev,) = guard.tool_events
    assert ev.tool == "terminal" and ev.target
    # the call was made by this test file, which belongs to no installed package
    assert ev.distribution == ""
    assert langchain_core
