"""Agent middleware: apply an eyalsec-guard policy to every tool call of an agent.

Needs ``langchain`` (``pip install "langchain-eyalsec[middleware]"``).
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, List, Literal, Optional

from eyalsec_guard import GuardBlocked
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from ._guard import ToolEvent, ToolGuard, describe_block

__all__ = ["EyalSecGuardMiddleware"]


class EyalSecGuardMiddleware(AgentMiddleware):
    """Report or block what an agent's tools do while they run.

    ::

        from langchain.agents import create_agent
        from langchain_eyalsec import EyalSecGuardMiddleware

        guard = EyalSecGuardMiddleware(
            block={"command", "code", "deserialization", "network"},
            allow_hosts=["api.example.com"],
            on_block="tell_model",
        )
        agent = create_agent(model, tools=tools, middleware=[guard])
        agent.invoke({"messages": [{"role": "user", "content": "..."}]})
        for event in guard.events:
            print(event.tool, event.category, event.detail, event.blocked)

    The policy is judged at the operation a tool performs (the command that
    starts, the string that is evaluated, the class a pickle loads, the host
    that is connected to), so it holds however the prompt injection that asked
    for it was worded.

    Args:
        guard: A :class:`ToolGuard` to apply. Without it, one is built from
            the keyword arguments (``block``, ``report``, ``allow_commands``,
            ``allow_hosts``, ``sink``, ``log``, ``include_libraries``).
        on_block: ``"raise"`` (default) ends the run with
            ``eyalsec_guard.GuardBlocked``. ``"tell_model"`` answers the tool
            call with an error ``ToolMessage`` saying the operation was not
            allowed, and the agent goes on.
        tools: Names of the tools the policy applies to. Default: every tool.
    """

    def __init__(
        self,
        guard: Optional[ToolGuard] = None,
        *,
        on_block: Literal["raise", "tell_model"] = "raise",
        tools: Optional[List[str]] = None,
        **policy: Any,
    ):
        super().__init__()
        if guard is not None and policy:
            raise TypeError("pass either a ToolGuard or policy keyword arguments, not both")
        if on_block not in ("raise", "tell_model"):
            raise ValueError('on_block must be "raise" or "tell_model"')
        self.guard = guard if guard is not None else ToolGuard(**policy)
        self.on_block = on_block
        self.only = set(tools) if tools is not None else None

    @property
    def events(self) -> List[ToolEvent]:
        """Every record so far, each naming the tool that was running."""
        return self.guard.tool_events

    @property
    def blocked(self) -> List[ToolEvent]:
        """The records of operations that were stopped."""
        return self.guard.blocked

    def _applies(self, request: Any) -> bool:
        return self.only is None or request.tool_call.get("name") in self.only

    def _answer(self, request: Any, exc: GuardBlocked) -> ToolMessage:
        call = request.tool_call
        return ToolMessage(
            content=describe_block(exc),
            tool_call_id=call.get("id"),
            name=call.get("name"),
            status="error",
        )

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if not self._applies(request):
            return handler(request)
        call = request.tool_call
        with self.guard.tool(call.get("name") or "tool", call.get("id")) as scope:
            try:
                result = handler(request)
            except GuardBlocked as exc:
                if self.on_block == "tell_model":
                    return self._answer(request, exc)
                raise
            if scope.blocked:  # the tool caught the block itself
                if self.on_block == "tell_model":
                    return self._answer(request, GuardBlocked(scope.blocked[0]))
                scope.raise_if_blocked()
            return result

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if not self._applies(request):
            return await handler(request)
        call = request.tool_call
        with self.guard.tool(call.get("name") or "tool", call.get("id")) as scope:
            try:
                result = await handler(request)
            except GuardBlocked as exc:
                if self.on_block == "tell_model":
                    return self._answer(request, exc)
                raise
            if scope.blocked:  # the tool caught the block itself
                if self.on_block == "tell_model":
                    return self._answer(request, GuardBlocked(scope.blocked[0]))
                scope.raise_if_blocked()
            return result
