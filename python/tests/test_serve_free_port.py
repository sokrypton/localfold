"""Unit tests for localfold.serve.free_port validation and ephemeral port handling."""

import errno
import socket
import pytest

from localfold.serve import free_port


def _make_fake_socket(on_bind, sockname=None):
    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def setsockopt(self, *args):
            pass

        def bind(self, addr):
            on_bind(addr)

        def getsockname(self):
            return sockname

    return lambda *a, **kw: FakeSocket()


def _bind_ephemeral_with_headroom(max_port=65535 - 50):
    """Return a listening socket on 127.0.0.1 with port <= max_port so the full 50-port window fits."""
    retired = []
    try:
        for _ in range(128):
            s = socket.socket()
            retired.append(s)
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            if port <= max_port:
                return retired.pop(), port
        raise AssertionError(f"could not allocate an ephemeral port <= {max_port} after 128 attempts")
    finally:
        for s in retired:
            s.close()


def test_free_port_ephemeral_zero_returns_bound_port():
    port = free_port("127.0.0.1", 0)
    assert isinstance(port, int)
    assert 1 <= port <= 65535


def test_free_port_ephemeral_zero_binds_host_and_port_zero_mocked(monkeypatch):
    attempted = []
    monkeypatch.setattr(
        socket,
        "socket",
        _make_fake_socket(lambda addr: attempted.append(addr), sockname=("127.0.0.1", 43210)),
    )
    assert free_port("127.0.0.1", 0) == 43210
    assert attempted == [("127.0.0.1", 0)]


def test_free_port_returns_wanted_when_free_mocked(monkeypatch):
    attempted = []
    monkeypatch.setattr(socket, "socket", _make_fake_socket(lambda addr: attempted.append(addr)))
    assert free_port("127.0.0.1", 8710) == 8710
    assert attempted == [("127.0.0.1", 8710)]


def test_free_port_advances_past_occupied_mocked(monkeypatch):
    attempted = []

    def bind_second(addr):
        attempted.append(addr)
        if addr[1] == 8710:
            raise OSError(errno.EADDRINUSE, "address in use")

    monkeypatch.setattr(socket, "socket", _make_fake_socket(bind_second))
    assert free_port("127.0.0.1", 8710) == 8711
    assert attempted == [("127.0.0.1", 8710), ("127.0.0.1", 8711)]


def test_free_port_advances_past_occupied_real_socket():
    holder, occupied = _bind_ephemeral_with_headroom()
    try:
        chosen = free_port("127.0.0.1", occupied)
        assert occupied < chosen <= min(occupied + 49, 65535)
    finally:
        holder.close()


def test_free_port_returns_wanted_when_free_real_socket():
    holder, candidate = _bind_ephemeral_with_headroom()
    holder.close()
    chosen = free_port("127.0.0.1", candidate)
    assert candidate <= chosen <= min(candidate + 49, 65535)


@pytest.mark.parametrize("bad_port", [-1, -100, 65536, 70000, False, True, 8710.5, 8710.0, None, "8710"])
def test_free_port_rejects_invalid_ports(bad_port):
    with pytest.raises(SystemExit, match="invalid port"):
        free_port("127.0.0.1", bad_port)


@pytest.mark.parametrize("start,expected", [
    (8710, list(range(8710, 8760))),
    (65530, [65530, 65531, 65532, 65533, 65534, 65535]),
    (65535, [65535]),
])
def test_free_port_clamps_probe_range_and_respects_50_port_cap(monkeypatch, start, expected):
    attempted = []

    def busy_bind(addr):
        attempted.append(addr[1])
        raise OSError(errno.EADDRINUSE, "address in use")

    monkeypatch.setattr(socket, "socket", _make_fake_socket(busy_bind))
    with pytest.raises(SystemExit, match=f"no free port from {start}"):
        free_port("127.0.0.1", start)
    assert attempted == expected


def test_free_port_accepts_65535_boundary(monkeypatch):
    attempted = []
    monkeypatch.setattr(socket, "socket", _make_fake_socket(lambda addr: attempted.append(addr)))
    assert free_port("127.0.0.1", 65535) == 65535
    assert attempted == [("127.0.0.1", 65535)]


@pytest.mark.parametrize("wanted", [0, 8765])
def test_free_port_exits_immediately_on_gaierror(monkeypatch, wanted):
    calls = 0

    def bad_host_bind(_addr):
        nonlocal calls
        calls += 1
        raise socket.gaierror("name or service not known")

    monkeypatch.setattr(socket, "socket", _make_fake_socket(bad_host_bind))
    with pytest.raises(SystemExit, match="cannot resolve host"):
        free_port("nonexistent.invalid", wanted)
    assert calls == 1


@pytest.mark.parametrize("wanted,err_no,msg", [
    (0, errno.EADDRINUSE, "address in use"),
    (0, errno.EADDRNOTAVAIL, "cannot assign requested address"),
    (8710, errno.EADDRNOTAVAIL, "cannot assign requested address"),
    (80, errno.EACCES, "permission denied"),
])
def test_free_port_exits_immediately_on_bind_oserror(monkeypatch, wanted, err_no, msg):
    calls = 0

    def fail_bind(_addr):
        nonlocal calls
        calls += 1
        raise OSError(err_no, msg)

    monkeypatch.setattr(socket, "socket", _make_fake_socket(fail_bind))
    with pytest.raises(SystemExit, match="cannot bind"):
        free_port("192.0.2.1", wanted)
    assert calls == 1
