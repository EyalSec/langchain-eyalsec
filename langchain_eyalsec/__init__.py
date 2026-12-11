"""langchain-eyalsec: stop a prompt injection at the operation, in LangChain and LangGraph.

A LangChain integration over `eyalsec-guard <https://github.com/EyalSec/eyalsec-guard>`_,
by EyalSec. While a tool runs, a shell command, ``eval``/``exec`` of a string,
a pickle load or a connection to a host that is not allow-listed is reported,
and blocked when its category is blocked.

* :class:`EyalSecGuardMiddleware` for ``langchain.agents.create_agent``
* :class:`EyalSecGuardCallbackHandler` for any chain, agent or graph
* :func:`guarded_tool` and :func:`guard_tool` for single tools
"""

from __future__ import annotations

from typing import Any

from eyalsec_guard import Event, GuardBlocked

from ._guard import DEFAULT_BLOCK, ToolEvent, ToolGuard, ToolScope, current_scope
from .callbacks import EyalSecGuardCallbackHandler
from .tools import guard_tool, guard_tools, guarded_tool

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BLOCK",
    "Event",
    "EyalSecGuardCallbackHandler",
    "EyalSecGuardMiddleware",
    "GuardBlocked",
    "ToolEvent",
    "ToolGuard",
    "ToolScope",
    "current_scope",
    "guard_tool",
    "guard_tools",
    "guarded_tool",
    "__version__",
]


def __getattr__(name: str) -> Any:
    # the middleware needs `langchain`; the rest needs only `langchain-core`
    if name == "EyalSecGuardMiddleware":
        from .middleware import EyalSecGuardMiddleware

        return EyalSecGuardMiddleware
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
