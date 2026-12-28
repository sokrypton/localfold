"""Regression tests for server.py and serve.py hardening (LF-1..LF-4)."""

import json
import os
import socket
import threading
import urllib.error
import urllib.request

import pytest

from localfold import serve as lf_serve
from localfold import server as lf_server


def _raw_http(port, payload_bytes):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload_bytes)
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status = int(head.splitlines()[0].split()[1])
    return status, head.decode("latin1"), body


@pytest.fixture
def site_server(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<html>ok</html>")
    (site / "README.md").write_text("# readme\n")
    (site / ".git").mkdir()
    (site / ".git" / "config").write_text("[core]\nsecret=1\n")
    (site / "pyproject.toml").write_text("[project]\nname='localfold'\n")
    (site / "app").mkdir()
    (site / "app" / "ok.txt").write_text("app-ok")
    (site / "app" / ".hidden").write_text("hidden")
    (site / "js").mkdir()
    (site / "js" / "ok.txt").write_text("js-ok")

    outside = tmp_path / "secret.txt"
    outside.write_text("OUTSIDE_SECRET")
    os.symlink(str(outside), str(site / "escape.txt"))
    os.symlink(str(outside), str(site / "app" / "escape.txt"))

    monkeypatch.setattr(lf_server, "SITE", str(site))

    def _start(token=None, local=True, worker=None):
        lf_server.STOPPING.clear()
        httpd = lf_server.serve(0, token=token, host="127.0.0.1", worker=worker, gpu={}, local=local)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return httpd, httpd.server_address[1]

    started = []

    def factory(token=None, local=True, worker=None):
        httpd, port = _start(token=token, local=local, worker=worker)
        started.append(httpd)
        return port

    yield factory
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()
    lf_server.STOPPING.clear()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/", 200),
        ("/index.html", 200),
        ("/app/ok.txt", 200),
        ("/js/ok.txt", 200),
        ("/.git/config", 403),
        ("/README.md", 403),
        ("/;%2f..%2f.git%2fconfig", 403),
        ("/;%2f..%2fREADME.md", 403),
        ("//README.md", 403),
        ("//pyproject.toml", 403),
        ("/app/ok.txt;param", 403),
        ("/pyproject.toml", 403),
        ("/app/", 403),
        ("/js/", 403),
        ("/app/.hidden", 403),
        ("/escape.txt", 403),
        ("/app/escape.txt", 403),
        ("/%2e%2e/secret.txt", 403),
        ("/app/%2e%2e/%2e%2e/secret.txt", 403),
    ],
)
def test_static_serving_allowlist_blocks_secrets_listings_and_symlinks(site_server, path, expected):
    port = site_server(token=None, local=True)
    status, _, _ = _raw_http(port, f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
    assert status == expected


@pytest.mark.parametrize(
    "headers,expected",
    [
        ("Content-Type: text/plain\r\n", 415),
        ("Content-Type: application/json\r\nOrigin: https://evil.example\r\n", 403),
        ("Content-Type: application/json\r\nOrigin: http://[::1\r\n", 403),
        ("Content-Type: application/json\r\nOrigin: http://127.0.0.1/extra\r\n", 403),
        ("Content-Type: application/json\r\nSec-Fetch-Site: cross-site\r\n", 403),
        ("Content-Type: text/plain\r\nOrigin: https://evil.example\r\n", 403),
    ],
)
def test_local_post_rejects_csrf_and_non_json_content_type(site_server, headers, expected):
    port = site_server(token=None, local=True)
    body = b'{"op":"shutdown"}'
    req = (
        f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"{headers}"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    status, _, _ = _raw_http(port, req)
    assert status == expected
    assert not lf_server.STOPPING.is_set()


def test_local_post_accepts_same_origin_json(site_server):
    port = site_server(token=None, local=True)
    body = b'{"op":"unknown-ping"}'
    req = (
        f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\n"
        "Sec-Fetch-Site: same-origin\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    status, _, raw_body = _raw_http(port, req)
    assert status == 400
    assert "unknown op" in json.loads(raw_body)["error"]


def test_tokenized_remote_post_allows_cross_origin_json_only(site_server):
    port = site_server(token="s3cr3t", local=False)
    body = b'{"op":"unknown-ping"}'
    bad_ctype = (
        f"POST /in?t=s3cr3t HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        "Origin: https://colab.research.google.com\r\n"
        "Content-Type: text/plain\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    status, _, _ = _raw_http(port, bad_ctype)
    assert status == 415

    good = (
        f"POST /in?t=s3cr3t HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        "Origin: https://colab.research.google.com\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    status, _, raw_body = _raw_http(port, good)
    assert status == 400
    assert "unknown op" in json.loads(raw_body)["error"]


@pytest.mark.parametrize(
    "content_length,body,expected",
    [
        (str(lf_server.MAX_BODY + 1), b"", 413),
        ("10737418240", b"", 413),
        ("-1", b"", 400),
        ("not-a-number", b"", 400),
        ("5", b"[1,2]", 400),
    ],
)
def test_post_content_length_and_body_validation(site_server, content_length, body, expected):
    port = site_server(token="tok", local=False)
    req = (
        f"POST /in?t=tok HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {content_length}\r\n\r\n"
    ).encode() + body
    status, _, _ = _raw_http(port, req)
    assert status == expected


@pytest.mark.parametrize("bad_port", [0, -1, 65536, 70000])
def test_free_port_rejects_out_of_range(bad_port):
    with pytest.raises(ValueError, match="port"):
        lf_serve.free_port("127.0.0.1", bad_port)


@pytest.mark.parametrize(
    "argv",
    [
        ["--port", "0"],
        ["--port", "70000"],
        ["--token", ""],
        ["--token", "   "],
    ],
)
def test_serve_cli_rejects_invalid_port_and_empty_token(argv):
    with pytest.raises(SystemExit) as exc:
        lf_serve.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "host,expect_local",
    [
        ("0.0.0.0", False),
        ("::", False),
        ("127.0.0.1", True),
        ("::1", True),
        ("localhost", True),
    ],
)
def test_serve_non_loopback_drops_local_so_server_enforces_token(tmp_path, monkeypatch, host, expect_local):
    captured = {}
    monkeypatch.setattr(lf_serve, "site_dir", lambda: str(tmp_path))
    monkeypatch.setattr(lf_serve, "featurisers", lambda _cache: str(tmp_path))
    monkeypatch.setattr(lf_serve, "free_port", lambda _h, p: p)
    monkeypatch.setattr(lf_server, "main", lambda: captured.update(argv=list(os.sys.argv)))

    lf_serve.main(["--host", host, "--port", "8710", "--weights-dir", str(tmp_path), "--no-open"])
    argv = captured["argv"]
    assert ("--local" in argv) is expect_local
    assert f"--host={host}" in argv
    assert not any(arg.startswith("--token") for arg in argv)


def test_serve_forwards_leading_dash_token_for_server_argparse(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(lf_serve, "site_dir", lambda: str(tmp_path))
    monkeypatch.setattr(lf_serve, "featurisers", lambda _cache: str(tmp_path))
    monkeypatch.setattr(lf_serve, "free_port", lambda _h, p: p)

    def _capture_server_main():
        captured["argv"] = list(os.sys.argv)

    monkeypatch.setattr(lf_server, "main", _capture_server_main)
    lf_serve.main(["--host", "127.0.0.1", "--port", "8710", "--weights-dir", str(tmp_path), "--no-open", "--token=-mysecret"])
    argv = captured["argv"]
    assert "--token=-mysecret" in argv
    # Verify server.py's argparse accepts the forwarded argv without failing on leading '-'
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8710)
    p.add_argument("--token", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--native", action="store_true")
    p.add_argument("--open", action="store_true")
    p.add_argument("--local", action="store_true")
    parsed = p.parse_args(argv[1:])
    assert parsed.token == "-mysecret"


def test_free_port_raises_gaierror_on_unresolvable_host():
    with pytest.raises(socket.gaierror):
        lf_serve.free_port("nonexistent.invalid.localfold.test", 8710)


@pytest.mark.parametrize(
    "method,path,host_header,extra_headers,expected",
    [
        ("GET", "/down?since=0", "evil.attacker.com:{port}", "", 403),
        ("GET", "/health", "evil.attacker.com:{port}", "", 403),
        ("GET", "/index.html", "evil.attacker.com:{port}", "", 403),
        ("HEAD", "/index.html", "evil.attacker.com:{port}", "", 403),
        ("OPTIONS", "/in", "evil.attacker.com:{port}", "", 403),
        ("POST", "/in", "evil.attacker.com:{port}", "Origin: http://evil.attacker.com:{port}\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\n", 403),
        ("GET", "/down?since=0", "127.0.0.1:9999", "", 403),
        ("GET", "/down?since=0", "127.0.0.1:{port}?", "", 403),
        ("GET", "/down?since=0", "127.0.0.1:{port}#", "", 403),
        ("GET", "/down?since=0", "127.0.0.1:", "", 403),
        ("GET", "/down?since=0", "localhost", "", 403),
        ("GET", "/down?since=0", "127.0.0.1:{port}\r\nHost: evil.attacker.com:{port}", "", 403),
        ("GET", "/down?since=0", "127.0.0.1:{port}", "", 200),
        ("GET", "/down?since=0", "localhost:{port}", "", 200),
        ("GET", "/down?since=0", "[::1]:{port}", "", 200),
    ],
)
def test_local_host_validation_blocks_dns_rebinding(site_server, method, path, host_header, extra_headers, expected):
    port = site_server(token=None, local=True)
    host_val = host_header.format(port=port)
    extra = extra_headers.format(port=port)
    body = b'{"op":"stop"}' if method == "POST" else b""
    cl = f"Content-Length: {len(body)}\r\n" if method == "POST" else ""
    req = f"{method} {path} HTTP/1.1\r\nHost: {host_val}\r\n{extra}{cl}\r\n".encode() + body
    status, _, _ = _raw_http(port, req)
    assert status == expected


def test_tokenized_remote_allows_non_loopback_host(site_server):
    port = site_server(token="s3cr3t", local=False)
    req = f"GET /health?t=s3cr3t HTTP/1.1\r\nHost: colab.example.com:{port}\r\n\r\n".encode()
    status, _, _ = _raw_http(port, req)
    assert status == 200


@pytest.mark.parametrize(
    "query",
    [
        "since=0&wait=%C2%B2",
        "since=%C2%B2&wait=0",
        "since=0&wait=%D9%A5",
        "since=0&wait=" + ("9" * 5000),
        "since=" + ("9" * 5000) + "&wait=0",
    ],
)
def test_down_query_handles_unicode_and_oversized_digits(site_server, query):
    port = site_server(token=None, local=True)
    req = f"GET /down?{query} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
    status, _, body = _raw_http(port, req)
    assert status == 200
    assert "events" in json.loads(body)


def test_server_json_sanitizes_non_finite_and_rejects_nan_post(site_server):
    port = site_server(token=None, local=True)
    lf_server.push_event({
        "kind": "result",
        "seq": 0,
        "at": 1700000000000,
        "payload": {"confidence": {"ptm": float("nan"), "iptm": float("inf"), "neg": float("-inf")}},
    })
    req = f"GET /down?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
    status, _, body = _raw_http(port, req)
    assert status == 200

    def _forbid(constant):
        raise AssertionError(f"unexpected non-finite JSON constant: {constant}")

    parsed = json.loads(body.decode("utf-8"), parse_constant=_forbid)
    conf = parsed["events"][-1]["payload"]["confidence"]
    assert conf == {"ptm": None, "iptm": None, "neg": None}

    for bad_body in (b'{"op":"fold","payload":{"x":NaN}}', b'{"op":"fold","payload":{"x":Infinity}}'):
        post = (
            f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Origin: http://127.0.0.1:{port}\r\nSec-Fetch-Site: same-origin\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(bad_body)}\r\n\r\n"
        ).encode() + bad_body
        p_status, _, p_raw = _raw_http(port, post)
        assert p_status == 400
        assert "non-finite JSON constant" in json.loads(p_raw)["error"]


@pytest.mark.parametrize(
    "headers,body,expected",
    [
        ("Content-Length: 13\r\nContent-Length: 999999999\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: 13\r\nContent-Length: 13\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: +13\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: 1_3\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: +1_3\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: -1\r\n", b"", 400),
        ("Content-Length: \xd9\xa1\xd9\xa3\r\n", b'{"op":"stop"}', 400),
        ("Content-Length: " + ("9" * 40) + "\r\n", b"", 413),
        ("Content-Length: " + ("0" * 5000) + "13\r\n", b'{"op":"stop"}', 200),
        ("Transfer-Encoding: chunked\r\n", b"d\r\n{\"op\":\"stop\"}\r\n0\r\n\r\n", 501),
        ("Transfer-Encoding: chunked\r\nContent-Length: 13\r\n", b'{"op":"stop"}', 400),
    ],
)
def test_w5l_03_post_rejects_duplicate_non_rfc_content_length_and_chunked(site_server, headers, body, expected):
    port = site_server(token=None, local=True)
    req = (
        f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\nSec-Fetch-Site: same-origin\r\n"
        f"Content-Type: application/json\r\n"
    ).encode("latin1") + headers.encode("latin1") + b"\r\n" + body
    status, _, _ = _raw_http(port, req)
    assert status == expected


def test_w5l_01_worker_read_unwedges_folding_on_malformed_stdout(monkeypatch):
    import io as _io

    monkeypatch.setattr(lf_server, "EVENTS", [])
    monkeypatch.setattr(lf_server, "FOLDING", {"on": True})
    killed = []
    monkeypatch.setattr(lf_server, "kill_group", lambda proc: killed.append(proc))

    w = lf_server.Worker.__new__(lf_server.Worker)
    w.lock = threading.Lock()
    w.seq = 0
    proc = type("Proc", (), {"stdout": _io.StringIO('{"kind":"result","payload":{"pae":[nan]}}\n')})()
    w.proc = proc

    w._read(proc)
    assert lf_server.FOLDING["on"] is False
    assert w.proc is None
    assert killed == [proc]
    assert any(ev.get("kind") == "result" and "malformed worker output" in ev.get("payload", {}).get("error", "")
               for ev in lf_server.EVENTS)


def test_w5l_01_stale_worker_stdout_ignored_and_decode_error_detaches(monkeypatch):
    import io as _io

    monkeypatch.setattr(lf_server, "EVENTS", [])
    monkeypatch.setattr(lf_server, "FOLDING", {"on": True})
    killed = []
    monkeypatch.setattr(lf_server, "kill_group", lambda proc: killed.append(proc))

    w = lf_server.Worker.__new__(lf_server.Worker)
    w.lock = threading.Lock()
    w.seq = 0
    proc1 = type("Proc", (), {"stdout": _io.StringIO('{"truncated\n')})()
    proc2 = type("Proc", (), {"stdout": _io.StringIO("")})()
    w.proc = proc2

    w._read(proc1)
    assert lf_server.FOLDING["on"] is True
    assert w.proc is proc2
    assert killed == []
    assert lf_server.EVENTS == []

    class _BadUtf8Stream:
        def __iter__(self):
            return self

        def __next__(self):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")

    proc3 = type("Proc", (), {"stdout": _BadUtf8Stream()})()
    w.proc = proc3
    with pytest.raises(UnicodeDecodeError):
        w._read(proc3)
    assert lf_server.FOLDING["on"] is False
    assert w.proc is None
    assert killed == [proc3]


def test_w5l_01_post_fold_resets_folding_when_worker_fold_raises(site_server, monkeypatch):
    class _BrokenWorker:
        def fold(self, _payload):
            raise BrokenPipeError("worker stdin closed")

        def stop(self):
            pass

    monkeypatch.setattr(lf_server, "FOLDING", {"on": False})
    port = site_server(token=None, local=True, worker=_BrokenWorker())
    body = b'{"op":"fold","payload":{}}'
    req = (
        f"POST /in HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\nSec-Fetch-Site: same-origin\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    try:
        _raw_http(port, req)
    except Exception:
        pass
    assert lf_server.FOLDING["on"] is False
