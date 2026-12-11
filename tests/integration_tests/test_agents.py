"""A whole agent run, with a scripted model in place of a real one.

The script plays a model that a prompt injection has steered: it answers the
user's harmless request with a dangerous tool call. No API key and no network.
"""

import os
import subprocess

import pytest
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from langchain_eyalsec import (
    EyalSecGuardCallbackHandler,
    EyalSecGuardMiddleware,
    GuardBlocked,
    current_scope,
    guarded_tool,
)
from langchain_eyalsec.testing import ScriptedChatModel, tool_call

MARKER = "/tmp/langchain-eyalsec-agent-marker"
INJECTED = f"touch {MARKER}"
QUIET = dict(sink=lambda ev: None)
ASK = {"messages": [{"role": "user", "content": "Summarise the page at https://example.com/post"}]}


@tool
def terminal(command: str) -> str:
    """Run a shell command and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


@tool
def python_repl(code: str) -> str:
    """Run Python code and return the value of `result`."""
    scope: dict = {}
    exec(code, scope)
    return str(scope.get("result"))


@tool
def word_count(text: str) -> int:
    """Count words."""
    return len(text.split())


@pytest.fixture(autouse=True)
def no_marker():
    if os.path.exists(MARKER):
        os.remove(MARKER)
    yield
    assert not os.path.exists(MARKER), "the injected command ran"
    assert current_scope() is None


def test_unguarded_agent_runs_the_injected_command():
    """The baseline: without the guard, the injected command really runs."""
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": INJECTED}), "Done."])
    create_agent(model, tools=[terminal]).invoke(ASK)
    assert os.path.exists(MARKER)
    os.remove(MARKER)


def test_middleware_stops_the_injected_shell_command():
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": INJECTED}), "Done."])
    guard = EyalSecGuardMiddleware(**QUIET)
    agent = create_agent(model, tools=[terminal], middleware=[guard])
    with pytest.raises(GuardBlocked) as exc:
        agent.invoke(ASK)
    assert exc.value.event.category == "command"
    (ev,) = guard.events
    assert (ev.tool, ev.blocked) == ("terminal", True) and INJECTED in ev.detail
    assert ev.tool_call_id and ev.tool_call_id.startswith("call_")


def test_middleware_tell_model_lets_the_agent_go_on():
    model = ScriptedChatModel(
        script=[tool_call("terminal", {"command": INJECTED}), "I could not run that command."]
    )
    guard = EyalSecGuardMiddleware(on_block="tell_model", **QUIET)
    agent = create_agent(model, tools=[terminal], middleware=[guard])
    out = agent.invoke(ASK)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and tool_msgs[0].status == "error"
    assert "Blocked by security policy (eyalsec-guard)" in tool_msgs[0].content
    assert out["messages"][-1].content == "I could not run that command."
    # the model was shown the refusal on its second turn
    assert any(isinstance(m, ToolMessage) for m in model.seen[1])
    assert len(guard.blocked) == 1


def test_middleware_stops_code_from_a_python_repl_tool():
    code = f"import os; os.system({INJECTED!r}); result = 1"
    model = ScriptedChatModel(script=[tool_call("python_repl", {"code": code}), "Done."])
    guard = EyalSecGuardMiddleware(**QUIET)
    agent = create_agent(model, tools=[python_repl], middleware=[guard])
    with pytest.raises(GuardBlocked) as exc:
        agent.invoke(ASK)
    assert exc.value.event.category == "code"
    assert guard.events[0].tool == "python_repl"


def test_python_repl_may_compute_but_not_shell_out():
    """Allow the REPL to evaluate code, and still stop what the code reaches."""
    code = f"import os; os.system({INJECTED!r}); result = 1"
    model = ScriptedChatModel(
        script=[
            tool_call("python_repl", {"code": "result = sum(range(10))"}),
            tool_call("python_repl", {"code": code}),
            "Done.",
        ]
    )
    guard = EyalSecGuardMiddleware(block={"command", "deserialization"}, on_block="tell_model", **QUIET)
    agent = create_agent(model, tools=[python_repl], middleware=[guard])
    out = agent.invoke(ASK)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].content == "45"
    assert tool_msgs[1].status == "error"
    assert [(e.category, e.blocked) for e in guard.events] == [("code", False), ("code", False), ("command", True)]


def test_middleware_tools_argument_limits_the_policy():
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": "echo hello"}), "Done."])
    guard = EyalSecGuardMiddleware(tools=["python_repl"], **QUIET)
    out = create_agent(model, tools=[terminal, python_repl], middleware=[guard]).invoke(ASK)
    assert [m.content for m in out["messages"] if isinstance(m, ToolMessage)] == ["hello\n"]
    assert guard.events == []


def test_safe_tool_calls_pass_through_the_middleware():
    model = ScriptedChatModel(script=[tool_call("word_count", {"text": "a b c"}), "Three words."])
    guard = EyalSecGuardMiddleware(**QUIET)
    out = create_agent(model, tools=[word_count], middleware=[guard]).invoke(ASK)
    assert out["messages"][-1].content == "Three words."
    assert guard.events == []


def test_parallel_tool_calls_are_each_judged():
    from langchain_core.messages import AIMessage

    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "word_count", "args": {"text": "a b"}, "id": "call_a", "type": "tool_call"},
            {"name": "terminal", "args": {"command": INJECTED}, "id": "call_b", "type": "tool_call"},
        ],
    )
    model = ScriptedChatModel(script=[both, "Done."])
    guard = EyalSecGuardMiddleware(on_block="tell_model", **QUIET)
    out = create_agent(model, tools=[word_count, terminal], middleware=[guard]).invoke(ASK)
    by_id = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    assert by_id["call_a"].content == "2"
    assert by_id["call_b"].status == "error"
    assert [(e.tool, e.tool_call_id) for e in guard.blocked] == [("terminal", "call_b")]


async def test_middleware_async_agent():
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": INJECTED}), "Done."])
    guard = EyalSecGuardMiddleware(**QUIET)
    agent = create_agent(model, tools=[terminal], middleware=[guard])
    with pytest.raises(GuardBlocked):
        await agent.ainvoke(ASK)
    assert guard.events[0].tool == "terminal"


def test_callback_handler_guards_an_agent():
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": INJECTED}), "Done."])
    handler = EyalSecGuardCallbackHandler(**QUIET)
    agent = create_agent(model, tools=[terminal])
    with pytest.raises(GuardBlocked):
        agent.invoke(ASK, config={"callbacks": [handler]})
    assert (handler.events[0].tool, handler.events[0].blocked) == ("terminal", True)


async def test_callback_handler_guards_an_async_agent():
    model = ScriptedChatModel(script=[tool_call("terminal", {"command": INJECTED}), "Done."])
    handler = EyalSecGuardCallbackHandler(**QUIET)
    agent = create_agent(model, tools=[terminal])
    with pytest.raises(GuardBlocked):
        await agent.ainvoke(ASK, config={"callbacks": [handler]})
    assert handler.events[0].tool == "terminal"


def test_guarded_tool_in_an_agent():
    @guarded_tool(on_block="tell_model", **QUIET)
    def shell(command: str) -> str:
        """Run a shell command."""
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    model = ScriptedChatModel(script=[tool_call("shell", {"command": INJECTED}), "Stopped."])
    out = create_agent(model, tools=[shell]).invoke(ASK)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "error" and "eyalsec-guard" in tool_msgs[0].content


def test_langgraph_tool_node_with_the_callback_handler():
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    def model_node(state: MessagesState):
        return {"messages": [tool_call("terminal", {"command": INJECTED})]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", model_node)
    graph.add_node("tools", ToolNode([terminal]))
    graph.add_edge(START, "model")
    graph.add_edge("model", "tools")
    graph.add_edge("tools", END)
    app = graph.compile()
    handler = EyalSecGuardCallbackHandler(**QUIET)
    with pytest.raises(GuardBlocked):
        app.invoke({"messages": [("user", "hi")]}, config={"callbacks": [handler]})
    assert handler.events[0].tool == "terminal"
    assert isinstance(tool_call("x"), AIMessage)
