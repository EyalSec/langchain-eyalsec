"""The policy applies inside a tool call, and only there."""

import http.server
import os
import pickle
import socket
import subprocess
import sys
import threading
import urllib.request

import pytest

from langchain_eyalsec import GuardBlocked, ToolGuard, current_scope


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned-by-pickle",))


def quiet(**kw):
    kw.setdefault("sink", lambda ev: None)
    return ToolGuard(**kw)


def test_nothing_happens_outside_a_tool_call():
    guard = quiet(block={"command", "code", "deserialization", "network"})
    out = subprocess.run([sys.executable, "-c", "print('ok')"], capture_output=True, text=True)
    assert out.stdout.strip() == "ok"
    assert eval("1 + 1") == 2
    assert guard.events == []
    assert current_scope() is None


def test_shell_command_is_blocked_inside_a_tool_call():
    guard = quiet()
    with guard.tool("terminal", "call_1") as call:
        with pytest.raises(GuardBlocked) as exc:
            subprocess.run("echo pwned > /tmp/langchain-eyalsec-should-not-exist", shell=True)
    assert not os.path.exists("/tmp/langchain-eyalsec-should-not-exist")
    (ev,) = call.events
    assert ev.category == "command" and ev.blocked
    assert ev.tool == "terminal" and ev.tool_call_id == "call_1"
    assert "echo pwned" in ev.detail
    assert exc.value.event.tool == "terminal"
    assert guard.blocked == [ev]


def test_os_system_is_blocked():
    guard = quiet()
    with guard.tool("terminal"):
        with pytest.raises(GuardBlocked):
            os.system("id")


def test_eval_and_exec_of_a_string_are_blocked():
    guard = quiet()
    with guard.tool("python_repl") as call:
        with pytest.raises(GuardBlocked):
            eval("__import__('os').getcwd()")
        with pytest.raises(GuardBlocked):
            exec("x = 1")
    assert [e.category for e in call.events] == ["code", "code"]
    assert "__import__('os')" in call.events[0].detail


def test_pickle_load_is_blocked_before_the_payload_runs():
    payload = pickle.dumps(_Evil())
    guard = quiet()
    with guard.tool("load_cache") as call:
        with pytest.raises(GuardBlocked):
            pickle.loads(payload)
    (ev,) = call.events
    assert ev.category == "deserialization" and ev.blocked
    assert ev.detail.endswith(".system")


def test_host_that_is_not_allow_listed_is_blocked():
    guard = quiet(block={"network"}, allow_hosts=["api.example.com"])
    with guard.tool("fetch") as call:
        with pytest.raises(GuardBlocked):
            socket.getaddrinfo("metadata.internal.invalid", 80)
        with pytest.raises(GuardBlocked):
            socket.create_connection(("169.254.169.254", 80), timeout=1)
    assert all(e.category == "network" and e.blocked for e in call.events)
    assert "169.254.169.254" in call.events[-1].detail


@pytest.fixture
def local_http():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()


def test_allow_listed_host_is_reached(local_http):
    guard = quiet(block={"network"})  # localhost is allowed by default
    with guard.tool("fetch") as call:
        body = urllib.request.urlopen(local_http, timeout=5).read()
    assert body == b"hello"
    assert call.blocked == []


def test_urllib_request_to_another_host_is_blocked():
    guard = quiet(block={"network"})
    with guard.tool("fetch") as call:
        with pytest.raises(GuardBlocked):
            urllib.request.urlopen("http://internal-admin.invalid/secrets", timeout=1)
    assert call.blocked and "internal-admin.invalid" in call.blocked[0].detail


def test_allowed_command_runs():
    guard = quiet(allow_commands=[r"^echo$"])
    with guard.tool("terminal") as call:
        out = subprocess.run(["echo", "hi"], capture_output=True, text=True)
        with pytest.raises(GuardBlocked):
            subprocess.run(["id"])
    assert out.stdout.strip() == "hi"
    assert [e.blocked for e in call.events] == [False, True]


def test_report_only_records_and_lets_the_call_run():
    guard = quiet(block=())
    with guard.tool("terminal") as call:
        out = subprocess.run(["echo", "hi"], capture_output=True, text=True)
    assert out.stdout.strip() == "hi"
    (ev,) = call.events
    assert ev.category == "command" and not ev.blocked


def test_the_record_names_the_line_of_the_tool():
    guard = quiet()

    def my_tool():
        subprocess.run(["id"])  # the line the record should name

    with guard.tool("my_tool") as call:
        with pytest.raises(GuardBlocked):
            my_tool()
    assert __file__ in call.events[0].site and "in my_tool" in call.events[0].site


def test_records_go_to_the_sink_with_the_tool_name():
    seen = []
    guard = ToolGuard(sink=seen.append)
    with guard.tool("terminal"):
        with pytest.raises(GuardBlocked):
            os.system("id")
    assert seen[0].tool == "terminal"
    assert '"tool": "terminal"' in seen[0].to_json()


def test_scope_is_per_context_not_per_process():
    guard = quiet()
    results = {}

    def other_thread():
        results["scope"] = current_scope()
        results["out"] = subprocess.run(["echo", "free"], capture_output=True, text=True).stdout.strip()

    with guard.tool("terminal"):
        t = threading.Thread(target=other_thread)
        t.start()
        t.join()
    # A thread that is not part of the tool call is not judged by its policy.
    # (On Python builds where new threads inherit the caller's context, the
    # thread is part of the tool call and is judged with it.)
    if results["scope"] is None:
        assert results["out"] == "free"


def test_raise_if_blocked_reports_a_block_the_tool_swallowed():
    guard = quiet()
    with guard.tool("terminal") as call:
        try:
            os.system("id")
        except Exception:
            pass
    with pytest.raises(GuardBlocked):
        call.raise_if_blocked()


def test_unknown_category_is_refused():
    with pytest.raises(ValueError):
        ToolGuard(block={"shell"})


def test_works_next_to_a_process_wide_eyalsec_guard():
    import eyalsec_guard

    seen = []
    eyalsec_guard.install(block=(), sink=seen.append)
    try:
        guard = quiet()
        subprocess.run(["echo", "outside"], capture_output=True)
        with guard.tool("terminal") as call:
            with pytest.raises(GuardBlocked):
                subprocess.run(["id"])
        # the process-wide guard watches the whole program, the tool policy judges its own call
        assert "echo outside" in [e.detail for e in seen if e.category == "command"]
        assert [e.detail for e in call.events] == ["id"]
    finally:
        eyalsec_guard.uninstall()


def test_one_command_is_one_record():
    guard = quiet(block=())
    with guard.tool("terminal") as call:
        subprocess.run(["echo", "a"], capture_output=True)
        subprocess.run("echo b", shell=True, capture_output=True)
        os.posix_spawn("/bin/true", ["/bin/true"], os.environ)
    assert [e.event for e in call.events] == ["subprocess.Popen", "subprocess.Popen", "os.posix_spawn"]
