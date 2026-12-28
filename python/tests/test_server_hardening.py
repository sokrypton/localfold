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

    def _start(token=None, local=True):
        lf_server.STOPPING.clear()
        httpd = lf_server.serve(0, token=token, host="127.0.0.1", worker=None, gpu={}, local=local)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return httpd, httpd.server_address[1]

    started = []

    def factory(token=None, local=True):
        httpd, port = _start(token=token, local=local)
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
    "host,expect_local,expect_token",
    [
        ("0.0.0.0", False, True),
        ("::", False, True),
        ("127.0.0.1", True, False),
        ("localhost", True, False),
    ],
)
def test_serve_non_loopback_enforces_token_and_drops_local(tmp_path, monkeypatch, host, expect_local, expect_token):
    captured = {}
    monkeypatch.setattr(lf_serve, "site_dir", lambda: str(tmp_path))
    monkeypatch.setattr(lf_serve, "featurisers", lambda _cache: str(tmp_path))
    monkeypatch.setattr(lf_serve, "free_port", lambda _h, p: p)
    monkeypatch.setattr(lf_server, "main", lambda: captured.update(argv=list(os.sys.argv)))

    lf_serve.main(["--host", host, "--port", "8710", "--weights-dir", str(tmp_path), "--no-open"])
    argv = captured["argv"]
    assert ("--local" in argv) is expect_local
    assert ("--token" in argv) is expect_token
    if expect_token:
        token = argv[argv.index("--token") + 1]
        assert len(token) >= 16
