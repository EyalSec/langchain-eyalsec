"""``guarded_tool``: define a tool that runs under an eyalsec-guard policy."""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, List, Literal, Optional, Sequence, Union

from eyalsec_guard import GuardBlocked
from langchain_core.callbacks import BaseCallbackManager
from langchain_core.tools import BaseTool, ToolException
from langchain_core.tools import tool as _lc_tool

from ._guard import ToolGuard, describe_block
from .callbacks import EyalSecGuardCallbackHandler

__all__ = ["guarded_tool", "guard_tool", "guard_tools"]

OnBlock = Literal["raise", "tell_model"]
_POLICY_KEYS = (
    "block", "report", "allow_commands", "allow_hosts", "sink", "log",
    "include_libraries", "stack_depth", "dependencies", "project",
)


def _split(kwargs: dict) -> tuple:
    policy = {k: kwargs.pop(k) for k in _POLICY_KEYS if k in kwargs}
    return policy, kwargs


def _wrap(func: Callable, guard: ToolGuard, on_block: OnBlock, name: Optional[str]) -> Callable:
    label = name or getattr(func, "__name__", "tool")

    def _blocked(exc: GuardBlocked):
        if on_block == "tell_model":
            return ToolException(describe_block(exc))
        return exc

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def arun(*args: Any, **kwargs: Any) -> Any:
            with guard.tool(label) as call:
                try:
                    result = await func(*args, **kwargs)
                except GuardBlocked as exc:
                    raise _blocked(exc) from None
                if call.blocked:  # the function caught the block itself
                    raise _blocked(GuardBlocked(call.blocked[0]))
                return result

        return arun

    @functools.wraps(func)
    def run(*args: Any, **kwargs: Any) -> Any:
        with guard.tool(label) as call:
            try:
                result = func(*args, **kwargs)
            except GuardBlocked as exc:
                raise _blocked(exc) from None
            if call.blocked:  # the function caught the block itself
                raise _blocked(GuardBlocked(call.blocked[0]))
            return result

    return run


def guard_tool(tool: BaseTool, guard: Optional[ToolGuard] = None, **policy: Any) -> BaseTool:
    """Return a copy of an existing tool that runs under an eyalsec-guard policy.

    Works with any ``BaseTool``, including tools from other packages::

        from langchain_eyalsec import guard_tool

        shell = guard_tool(ShellTool(), block={"command"}, allow_commands=[r"^git$"])

    The original tool is left as it was. A blocked operation raises
    ``eyalsec_guard.GuardBlocked`` out of the tool call.
    """
    if guard is not None and policy:
        raise TypeError("pass either a ToolGuard or policy keyword arguments, not both")
    handler = EyalSecGuardCallbackHandler(guard if guard is not None else ToolGuard(**policy))
    existing = tool.callbacks
    if existing is None:
        callbacks: Any = [handler]
    elif isinstance(existing, BaseCallbackManager):
        callbacks = existing.copy()
        callbacks.add_handler(handler, inherit=False)
    else:
        callbacks = [*existing, handler]
    return tool.model_copy(update={"callbacks": callbacks})


def guard_tools(tools: Sequence[BaseTool], guard: Optional[ToolGuard] = None, **policy: Any) -> List[BaseTool]:
    """Apply one policy to a list of tools; see :func:`guard_tool`."""
    if guard is not None and policy:
        raise TypeError("pass either a ToolGuard or policy keyword arguments, not both")
    shared = guard if guard is not None else ToolGuard(**policy)
    return [guard_tool(t, shared) for t in tools]


def guarded_tool(
    *args: Any,
    guard: Optional[ToolGuard] = None,
    on_block: OnBlock = "raise",
    **kwargs: Any,
) -> Union[BaseTool, Callable[[Callable], BaseTool]]:
    """Drop-in for ``langchain_core.tools.tool`` that guards the tool's body.

    ::

        from langchain_eyalsec import guarded_tool

        @guarded_tool
        def run_report(name: str) -> str:
            "Build the named report."
            ...

        @guarded_tool(block={"command", "network"}, allow_hosts=["api.example.com"])
        def fetch(url: str) -> str:
            "Fetch a page from the partner API."
            ...

    Policy arguments (``block``, ``report``, ``allow_commands``,
    ``allow_hosts``, ``sink``, ``log``, ``include_libraries``) are those of
    :class:`ToolGuard`, or pass a shared ``guard``. Every other argument goes
    to ``langchain_core.tools.tool`` unchanged.

    Args:
        on_block: ``"raise"`` (default) lets ``eyalsec_guard.GuardBlocked``
            end the run. ``"tell_model"`` turns the block into the tool's
            answer, so the agent goes on and the model reads that the
            operation was not allowed.
    """
    if on_block not in ("raise", "tell_model"):
        raise ValueError('on_block must be "raise" or "tell_model"')
    policy, tool_kwargs = _split(kwargs)
    if guard is not None and policy:
        raise TypeError("pass either a ToolGuard or policy keyword arguments, not both")
    shared = guard if guard is not None else ToolGuard(**policy)
    handle_tool_error = tool_kwargs.pop("handle_tool_error", on_block == "tell_model")

    def build(target: Any, *names: str) -> BaseTool:
        if isinstance(target, BaseTool):
            return guard_tool(target, shared)
        tool_name = names[0] if names else None
        built = _lc_tool(*names, **tool_kwargs)(_wrap(target, shared, on_block, tool_name))
        if handle_tool_error:
            built.handle_tool_error = handle_tool_error
        return built

    # @guarded_tool
    if len(args) == 1 and (callable(args[0]) or isinstance(args[0], BaseTool)) and not isinstance(args[0], str):
        return build(args[0])
    # guarded_tool("name", func)
    if len(args) == 2 and isinstance(args[0], str) and callable(args[1]):
        return build(args[1], args[0])
    # @guarded_tool(...), @guarded_tool("name", ...)
    if len(args) <= 1 and all(isinstance(a, str) for a in args):
        return lambda target: build(target, *args)
    raise TypeError("guarded_tool takes a function, a BaseTool or an optional tool name")
