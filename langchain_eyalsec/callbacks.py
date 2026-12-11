"""Callback handler: apply an eyalsec-guard policy around every tool run."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from ._guard import ToolEvent, ToolGuard, ToolScope

__all__ = ["EyalSecGuardCallbackHandler"]


class EyalSecGuardCallbackHandler(BaseCallbackHandler):
    """Report or block what tools do, for any chain, agent or graph.

    Pass the handler in ``config={"callbacks": [handler]}``. From the moment a
    tool starts until it ends, a shell command, ``eval``/``exec`` of a string,
    a pickle load or a connection to a host that is not allow-listed is
    recorded, and stopped with ``eyalsec_guard.GuardBlocked`` when its
    category is blocked.

    ::

        from langchain_eyalsec import EyalSecGuardCallbackHandler

        handler = EyalSecGuardCallbackHandler(
            block={"command", "code", "deserialization", "network"},
            allow_hosts=["api.example.com"],
        )
        agent.invoke(inputs, config={"callbacks": [handler]})
        for event in handler.events:
            print(event.tool, event.category, event.detail, event.blocked)

    Args:
        guard: A :class:`ToolGuard` to apply. Without it, one is built from
            the keyword arguments (``block``, ``report``, ``allow_commands``,
            ``allow_hosts``, ``sink``, ``log``, ``include_libraries``).
    """

    # Run in the caller's context and thread, so the tool that starts next
    # inherits the scope, and surface a failure of the handler itself.
    run_inline = True
    raise_error = True

    def __init__(self, guard: Optional[ToolGuard] = None, **policy: Any):
        if guard is not None and policy:
            raise TypeError("pass either a ToolGuard or policy keyword arguments, not both")
        self.guard = guard if guard is not None else ToolGuard(**policy)
        self._runs: Dict[UUID, Tuple[ToolScope, Any]] = {}

    @property
    def events(self) -> List[ToolEvent]:
        """Every record so far, each naming the tool that was running."""
        return self.guard.tool_events

    @property
    def blocked(self) -> List[ToolEvent]:
        """The records of operations that were stopped."""
        return self.guard.blocked

    def on_tool_start(
        self,
        serialized: Optional[Dict[str, Any]],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._runs[run_id] = self.guard.enter(name, kwargs.get("tool_call_id"))

    def _leave(self, run_id: UUID) -> Optional[ToolScope]:
        entered = self._runs.pop(run_id, None)
        if entered is None:
            return None
        scope, token = entered
        self.guard.leave(token)
        return scope

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        scope = self._leave(run_id)
        if scope is not None:
            scope.raise_if_blocked()

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._leave(run_id)
