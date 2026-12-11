"""The policy applied while a tool runs, and the audit hook that applies it."""

from __future__ import annotations

import contextvars
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Sequence
from urllib.parse import urlsplit

from eyalsec_guard import Event, Guard, GuardBlocked

__all__ = ["DEFAULT_BLOCK", "ToolEvent", "ToolGuard", "ToolScope", "current_scope"]

#: Categories blocked inside a tool call when none are named.
DEFAULT_BLOCK = frozenset({"command", "code", "deserialization"})

_PKG_DIR = os.path.realpath(os.path.dirname(os.path.abspath(__file__))) + os.sep


@dataclass
class ToolEvent(Event):
    """One risky operation a tool call performed.

    The fields of :class:`eyalsec_guard.Event` (``category``, ``event``,
    ``detail``, ``site``, ``stack``, ``blocked``, ...) plus the tool that was
    running.
    """

    tool: str = ""
    tool_call_id: Optional[str] = None


@dataclass
class ToolScope:
    """One running tool call: its name, its policy and what it did so far."""

    guard: "ToolGuard"
    tool: str
    tool_call_id: Optional[str] = None
    events: List[ToolEvent] = field(default_factory=list)

    @property
    def blocked(self) -> List[ToolEvent]:
        """The operations of this tool call that were stopped."""
        return [e for e in self.events if e.blocked]

    def raise_if_blocked(self) -> None:
        """Raise ``GuardBlocked`` if this tool call had an operation stopped.

        A tool that catches every exception still ends with the block: the
        operation did not run, and the tool call does not pass as a success.
        """
        stopped = self.blocked
        if stopped:
            raise GuardBlocked(stopped[0])


_scope: contextvars.ContextVar[Optional[ToolScope]] = contextvars.ContextVar(
    "langchain_eyalsec_tool_scope", default=None
)
_hooked = False
_hook_lock = threading.Lock()


def current_scope() -> Optional[ToolScope]:
    """The tool call running in this context, or None outside a tool."""
    return _scope.get()


def _audit(name: str, args: tuple) -> None:
    scope = _scope.get()
    if scope is not None:
        scope.guard(name, args)


def _ensure_hook() -> None:
    global _hooked
    if _hooked:
        return
    with _hook_lock:
        if not _hooked:
            sys.addaudithook(_audit)
            _hooked = True


class ToolGuard(Guard):
    """An eyalsec-guard policy that applies only while a tool call runs.

    ``ToolGuard`` takes the arguments of :class:`eyalsec_guard.Guard`. The
    model call, your own application code and other tools' calls outside the
    scope are left alone, so an allow-list written for one tool does not have
    to cover the rest of the program.

    Args:
        block: Categories stopped inside a tool call. A stopped operation
            raises ``eyalsec_guard.GuardBlocked`` at the line that tried it.
            Default: ``command``, ``code`` and ``deserialization``. Add
            ``network`` together with ``allow_hosts`` to pin a tool to the
            hosts it needs. Pass an empty set to report only.
        report: Categories recorded. Default: ``command``, ``code``,
            ``deserialization`` and ``network``; blocked categories are
            always recorded.
        allow_commands: Regular expressions of programs a tool may start.
        allow_hosts: Host names, IPs or globs a tool may connect to when
            ``network`` is blocked. Default: ``localhost``.
        sink: Called with each :class:`ToolEvent`. Without ``sink`` or
            ``log``, records go to stderr as JSON lines.
        log: Path of a JSON-lines file to append records to.
        include_libraries: Also judge ``eval``/``exec`` called from installed
            packages. Default True, because most tools are library code (a
            Python REPL tool evaluates the model's code from inside a
            package).
        **guard_options: Any other argument of ``eyalsec_guard.Guard``, for
            example ``dependencies=True`` to name the installed package
            whose code made each call.
    """

    def __init__(
        self,
        block: Optional[Iterable[str]] = DEFAULT_BLOCK,
        report: Optional[Iterable[str]] = None,
        allow_commands: Sequence[str] = (),
        allow_hosts: Sequence[str] = ("localhost", "127.0.0.1", "::1"),
        sink: Optional[Callable[[ToolEvent], None]] = None,
        log: Optional[str] = None,
        include_libraries: bool = True,
        stack_depth: int = 8,
        **guard_options,
    ):
        super().__init__(
            report=report,
            block=block,
            allow_commands=allow_commands,
            allow_hosts=allow_hosts,
            sink=sink,
            log=log,
            include_libraries=include_libraries,
            stack_depth=stack_depth,
            **guard_options,
        )
        _ensure_hook()

    # -- eyalsec_guard.Guard hooks -----------------------------------------
    def _is_own(self, path: str) -> bool:
        # frames of this package are plumbing, like eyalsec-guard's own
        return super()._is_own(path) or os.path.realpath(path).startswith(_PKG_DIR)

    def _describe(self, name: str, args, caller):
        described = super()._describe(name, args, caller)
        if name == "urllib.Request" and described is not None:
            # a request to an allow-listed host is allowed, like its connection
            host = urlsplit(str(args[0])).hostname
            allowed = bool(host) and self._host_allowed(host)
            return (described[0], allowed, *described[2:])
        return described

    def _emit(self, ev: Event) -> None:
        scope = _scope.get()
        tev = ToolEvent(
            **asdict(ev),
            tool=scope.tool if scope else "",
            tool_call_id=scope.tool_call_id if scope else None,
        )
        ev.tool = tev.tool  # the event GuardBlocked carries names the tool too
        ev.tool_call_id = tev.tool_call_id
        if scope is not None:
            scope.events.append(tev)
        super()._emit(tev)

    # -- scoping -------------------------------------------------------------
    def enter(self, tool: str, tool_call_id: Optional[str] = None):
        """Start applying this policy; returns ``(scope, token)`` for :meth:`leave`."""
        scope = ToolScope(self, tool, tool_call_id)
        return scope, _scope.set(scope)

    @staticmethod
    def leave(token) -> None:
        """Stop applying the policy started by :meth:`enter`."""
        try:
            _scope.reset(token)
        except ValueError:  # left from another context than it was entered in
            _scope.set(None)

    @contextmanager
    def tool(self, name: str, tool_call_id: Optional[str] = None) -> Iterator[ToolScope]:
        """Apply this policy to the code inside the ``with`` block.

        ::

            guard = ToolGuard(block={"command", "code"})
            with guard.tool("search") as call:
                run_the_tool()
            print(call.events)
        """
        scope, token = self.enter(name, tool_call_id)
        try:
            yield scope
        finally:
            self.leave(token)

    @property
    def tool_events(self) -> List[ToolEvent]:
        """Every record so far, each naming the tool that was running."""
        return list(self.events)

    @property
    def blocked(self) -> List[ToolEvent]:
        """The records of operations that were stopped."""
        return [e for e in self.events if e.blocked]


def describe_block(exc: GuardBlocked) -> str:
    """The text a model is shown when ``on_block="tell_model"``."""
    ev = exc.event
    return (
        f"Blocked by security policy (eyalsec-guard): this tool call tried a "
        f"{ev.category} operation ({ev.detail}) that is not allowed. "
        f"The operation did not run. Do not retry it."
    )
