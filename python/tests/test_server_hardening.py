"""Focused unit tests for python/localfold/server.py hardening."""
from __future__ import annotations

import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from localfold import server as srv


def _reset_broker_state():
    with srv.MAIL_LOCK:
        srv.EVENTS.clear()
        srv.EVENT_BASE = 0
        srv.FOLDING["on"] = False
    srv.STOPPING.clear()


def _start_server(tmp_path, *, token=None, local=True, worker=None, site=None):
    _reset_broker_state()
    old_site = srv.SITE
    if site is not None:
        srv.SITE = str(site)
    httpd = srv.serve(0, token, host="127.0.0.1", worker=worker, gpu={}, local=local)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port, old_site


def _stop_server(httpd, old_site):
    httpd.shutdown()
    httpd.server_close()
    srv.SITE = old_site
    _reset_broker_state()


def _request(port, method, path, *, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data, resp.headers
    finally:
        conn.close()


def _raw_http(port, raw_bytes):
    import socket

    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_bytes)
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    response = b"".join(chunks)
    status_line = response.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    return int(status_line.split()[1]), response


def test_static_allowlist_and_symlinked_js_root(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<html>ok</html>")
    (site / "dev.html").write_text("<html>dev</html>")
    (site / "app").mkdir()
    (site / "app" / "app.js").write_text("export const ok = 1;\n")
    (site / "app" / "sub").mkdir()
    (site / "app" / "sub" / "mod.js").write_text("export const sub = 2;\n")
    (site / "secret.txt").write_text("top-secret")
    (site / ".env").write_text("KEY=value")
    (site / "python").mkdir()
    (site / "python" / "server.py").write_text("# private")

    # External js tree outside site, symlinked at site/js (maintainer workflow).
    external_root = tmp_path / "external_js"
    (external_root / "fold").mkdir(parents=True)
    (external_root / "fold" / "index.js").write_text("export const fold = 3;\n")
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("do-not-leak")
    (external_root / "escape.js").symlink_to(outside_secret)
    (site / "js").symlink_to(external_root)

    httpd, port, old_site = _start_server(tmp_path, token=None, local=True, site=site)
    try:
        for ok_path in ("/", "/index.html", "/dev.html", "/app/app.js", "/app/sub/mod.js", "/js/fold/index.js"):
            status, body, _ = _request(port, "GET", ok_path)
            assert status == 200, f"expected 200 for {ok_path}, got {status}: {body!r}"

        blocked_paths = (
            "/secret.txt",
            "/.env",
            "/python/server.py",
            "/app/",
            "/js/",
            "/app/sub/",
            "/js/fold/",
            "/js/../secret.txt",
            "/js/%2e%2e/secret.txt",
            "/app/../secret.txt",
            "/js/escape.js",
            "//evil.example/index.html",
            "/index.html;%2f..%2f.env",
            "/index.html;%2f..%2fjs%2fescape.js",
            "/app/x;%2f..%2f..%2fsecret.txt",
            "/index.html;%2f..%2fapp%2f",
            "/index.html%20",
            "/app/app.js%00",
        )
        for bad_path in blocked_paths:
            status, _, headers = _request(port, "GET", bad_path)
            assert status == 403, f"expected 403 for GET {bad_path}, got {status} (Location={headers.get('Location')!r})"

        for bad_head in ("/.env", "/secret.txt", "/js/../secret.txt", "/js/escape.js", "/index.html;%2f..%2f.env"):
            status, raw_resp = _raw_http(
                port,
                f"HEAD {bad_head} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode(),
            )
            assert status == 403, f"expected 403 for HEAD {bad_head}, got {status}"
            _, body = raw_resp.split(b"\r\n\r\n", 1)
            assert body == b"", f"expected empty body for HEAD {bad_head}, got {body!r}"
    finally:
        _stop_server(httpd, old_site)


def test_host_header_hostname_only_allows_ssh_tunnel_and_blocks_evil(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<html>ok</html>")

    httpd, port, old_site = _start_server(tmp_path, token=None, local=True, site=site)
    try:
        tunnel_port = 9000 if port != 9000 else 9001
        for good_host in (f"localhost:{tunnel_port}", f"127.0.0.1:{tunnel_port}", f"[::1]:{tunnel_port}", "localhost"):
            status, _ = _raw_http(port, f"GET /health HTTP/1.1\r\nHost: {good_host}\r\nConnection: close\r\n\r\n".encode())
            assert status == 200, f"expected 200 for Host {good_host!r}, got {status}"
            status, _ = _raw_http(port, f"GET /index.html HTTP/1.1\r\nHost: {good_host}\r\nConnection: close\r\n\r\n".encode())
            assert status == 200, f"expected 200 for static GET with Host {good_host!r}, got {status}"

        for evil_host in (
            f"evil.example:{port}",
            f"localhost.evil.example:{port}",
            f"127.0.0.1.nip.io:{port}",
            f"localhost:{port}@evil.example",
            "localhost:",
            "localhost:99999",
            "localhost:" + "9" * 5000,
            "[::1]:" + "9" * 5000,
        ):
            status, _ = _raw_http(port, f"GET /health HTTP/1.1\r\nHost: {evil_host}\r\nConnection: close\r\n\r\n".encode())
            assert status == 403, f"expected 403 for GET /health Host {evil_host!r}, got {status}"
            status, _ = _raw_http(
                port,
                f'POST /in HTTP/1.1\r\nHost: {evil_host}\r\nContent-Length: 13\r\nConnection: close\r\n\r\n{{"op":"stop"}}'.encode(),
            )
            assert status == 403, f"expected 403 for POST /in Host {evil_host!r}, got {status}"

        # Duplicate Host header must be rejected.
        dup = f"GET /health HTTP/1.1\r\nHost: localhost:{port}\r\nHost: evil.example:{port}\r\nConnection: close\r\n\r\n"
        status, _ = _raw_http(port, dup.encode())
        assert status == 403
    finally:
        _stop_server(httpd, old_site)

    # Non-local tokenized server still accepts proxy Host headers.
    httpd, port, old_site = _start_server(tmp_path, token="tok123", local=False, site=site)
    try:
        req = f"GET /health?t=tok123 HTTP/1.1\r\nHost: runtime.colab.example:443\r\nConnection: close\r\n\r\n"
        status, _ = _raw_http(port, req.encode())
        assert status == 200
    finally:
        _stop_server(httpd, old_site)


@pytest.mark.parametrize(
    "raw_headers,body,expected",
    [
        (f"Content-Length: {64 * 1024 * 1024 + 1}\r\n", b"", 413),
        ("Content-Length: 999999999999999999999999999999\r\n", b"", 413),
        ("Content-Length: -5\r\n", b"", 400),
        ("Content-Length: abc\r\n", b"", 400),
        ("Content-Length: 2\r\nContent-Length: 2\r\n", b"{}", 400),
        ("Transfer-Encoding: chunked\r\n", b"2\r\n{}\r\n0\r\n\r\n", 501),
        ("Transfer-Encoding: chunked\r\nContent-Length: 2\r\n", b"{}", 400),
        ("Content-Length: 2\r\n", b"[]", 400),
        ("Content-Length: 4\r\n", b"null", 400),
        ("Content-Length: 3\r\n", b"123", 400),
    ],
)
def test_post_framing_and_object_validation(tmp_path, raw_headers, body, expected):
    httpd, port, old_site = _start_server(tmp_path, token=None, local=True)
    try:
        raw = (
            f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"{raw_headers}Connection: close\r\n\r\n"
        ).encode() + body
        status, _ = _raw_http(port, raw)
        assert status == expected
    finally:
        _stop_server(httpd, old_site)


def test_folding_flag_resets_when_worker_fold_raises(tmp_path):
    class FlakyWorker:
        def __init__(self):
            self.calls = 0

        def fold(self, payload):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("pipe broken")

        def stop(self):
            pass

    worker = FlakyWorker()
    httpd, port, old_site = _start_server(tmp_path, token=None, local=True, worker=worker)
    try:
        try:
            _request(port, "POST", "/in", body=b'{"op":"fold","payload":{}}')
        except (http.client.HTTPException, OSError):
            pass

        status, body, _ = _request(port, "GET", "/health")
        assert status == 200
        assert json.loads(body)["busy"] is False

        status, body, _ = _request(port, "POST", "/in", body=b'{"op":"fold","payload":{}}')
        assert status == 200
        assert worker.calls == 2
    finally:
        _stop_server(httpd, old_site)


@pytest.mark.parametrize("bad_line", ["not-valid-json\n", "[1, 2, 3]\n"])
def test_worker_read_malformed_line_fails_fold(monkeypatch, bad_line):
    _reset_broker_state()
    killed = []
    monkeypatch.setattr(srv, "kill_group", lambda proc: killed.append(proc))

    class FakeProc:
        def __init__(self, text):
            self.stdout = io.StringIO(text)

    worker = srv.Worker()
    proc = FakeProc(bad_line)
    worker.proc = proc
    with srv.MAIL_LOCK:
        srv.FOLDING["on"] = True

    worker._read(proc)

    assert worker.proc is None
    assert killed == [proc]
    with srv.MAIL_LOCK:
        assert srv.FOLDING["on"] is False
        assert len(srv.EVENTS) == 1
        assert srv.EVENTS[0]["kind"] == "result"
        assert "malformed" in srv.EVENTS[0]["payload"]["error"]


def test_worker_read_drops_stale_process_events(monkeypatch):
    _reset_broker_state()
    killed = []
    monkeypatch.setattr(srv, "kill_group", lambda proc: killed.append(proc))

    class FakeProc:
        def __init__(self, text):
            self.stdout = io.StringIO(text)

    worker = srv.Worker()
    stale = FakeProc('{"kind":"status","payload":"from-stale","at":1}\n')
    current = FakeProc("")
    worker.proc = current
    with srv.MAIL_LOCK:
        srv.FOLDING["on"] = True

    worker._read(stale)

    assert worker.proc is current
    assert killed == []
    with srv.MAIL_LOCK:
        assert srv.FOLDING["on"] is True
        assert srv.EVENTS == []


def test_worker_read_idle_malformed_does_not_fail_replacement_fold(monkeypatch):
    _reset_broker_state()
    killed = []

    class FakeProc:
        def __init__(self, text):
            self.stdout = io.StringIO(text)

    worker = srv.Worker()
    old_proc = FakeProc("not-valid-json\n")
    replacement = FakeProc("")
    worker.proc = old_proc

    def start_replacement_during_kill(proc):
        killed.append(proc)
        # Simulate a new fold starting on a replacement worker right after old_proc cleared self.proc.
        with srv.MAIL_LOCK:
            srv.FOLDING["on"] = True
        with worker.lock:
            worker.proc = replacement

    monkeypatch.setattr(srv, "kill_group", start_replacement_during_kill)

    worker._read(old_proc)

    assert killed == [old_proc]
    assert worker.proc is replacement
    with srv.MAIL_LOCK:
        assert srv.FOLDING["on"] is True
        assert srv.EVENTS == []


@pytest.mark.parametrize("host,expect_token", [("0.0.0.0", True), ("127.0.0.1", False)])
def test_local_flag_keeps_token_on_non_loopback_host(host, expect_token):
    proc = subprocess.Popen(
        [sys.executable, "python/localfold/server.py", "--port", "0", "--local", "--host", host],
        cwd=Path(__file__).resolve().parents[2],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        announced = None
        deadline = time.time() + 15
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            if line.startswith("BACKEND "):
                announced = json.loads(line[len("BACKEND "):])
                break
        assert announced is not None, "server did not emit BACKEND line"
        if expect_token:
            assert isinstance(announced["token"], str) and len(announced["token"]) >= 16
        else:
            assert announced["token"] is None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
