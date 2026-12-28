"""LocalFold's page, folding on a native port - this machine's GPU, or a runtime's reached over one URL.

    localfold serve                                                  # (the wheel) this machine, the browser opened
    python3 python/localfold/server.py --native --local --open       # the same from a checkout
    python3 python/localfold/server.py --port 8710 --native --token t   # a token of your own (Colab's notebook)

It serves the page - the reader's page is `index.html?backend=native&t=<token>` on it (with no token on the reader's
own machine, --local) - and brokers between that
page and one worker process, python/localfold/worker.py, which folds with the native port this machine has:
metal/ on Apple silicon, cuda/ on an NVIDIA card (Colab's runtime is one). Instead of the page's WebGPU code: twice
the speed on an M2, every model, no binding ceiling and no weights in the browser. /health says which (`native`).
Three routes carry that, all of them token-checked:

    GET  /health            what the card is, and whether a fold is running
    POST /in                the reader asks: {op: "fold"|"stop"|"shutdown", payload}
    GET  /down?since=N      the reader receives what the worker says

🔴 THERE IS NO BROWSER ON THIS SIDE ANY MORE. This used to open a headless
Chrome on `index.html?role=runtime` and relay folds to the page's own WebGPU
code; once every reader's fold went to CUDA nothing reached that page, and it
was removed with its mailbox (`/up`, `/out`), its weights proxy and its warm-up
(see docs/WEB.md, 2026-10-08). What the card is comes from the driver.

🔴 AND THIS PROCESS IS A POST OFFICE, NOT A DRIVER. The worker prints one
bridge event per line - a status write, a bar fraction, a sampler frame, a
contact map, the finished result - and each is numbered, stamped and held here
until the reader asks for it. Nothing is decided about a molecule in Python:
the worker's exporters read the job with the page's own reader.

🔴 THE TOKEN IS NOT OPTIONAL. Colab's proxy makes the port reachable to
whoever holds the notebook's URL, and anything that reaches it can spend the
GPU behind it - so every route checks the token before it reads a body, with
`hmac.compare_digest` rather than `==`, which is the one line that stops the
comparison leaking its answer in its timing.

🔴 AND CORS STAYS WIDE, WHICH IS ONLY SAFE BECAUSE OF THE TOKEN. The page is
same-origin with this server today, so nothing here needs it; it is kept for a
page a reader might point at a runtime from their own laptop, and an allow-list
of origins cannot be written for a URL that changes every session.
"""
import argparse
import hmac
import http.server
import ipaddress
import json
import os
import re
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# the checkout (python/localfold/ is two below it) - or, installed, whatever `localfold serve` says
REPO = os.environ.get("LOCALFOLD_REPO") or os.path.normpath(os.path.join(HERE, "..", ".."))
# ...and what is served: the checkout, or the wheel's built site
SITE = os.environ.get("LOCALFOLD_SITE_DIR") or REPO

# Only the public site's own assets are served statically; dotfiles, directory listings and out-of-root symlinks are refused.
STATIC_FILES = frozenset(("index.html", "dev.html", "favicon.ico"))
STATIC_DIRS = frozenset(("app", "js"))
MAX_BODY = 64 * 1024 * 1024


class _PayloadTooLarge(Exception):
    """POST body exceeds MAX_BODY."""


class _NotImplementedError(Exception):
    """Unsupported HTTP transfer framing."""


def _is_loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


try:
    from ._strict_json import sanitize_json as _sanitize_json
except ImportError:
    from _strict_json import sanitize_json as _sanitize_json


def _reject_non_finite(constant):
    raise ValueError(f"non-finite JSON constant: {constant}")


def _address_family(host):
    if not host:
        return socket.AF_INET
    try:
        return socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
    except ValueError:
        return socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)[0][0]


NATIVE = "metal" if sys.platform == "darwin" else "cuda"
# the native-only models, by the page's family name, and the exported bundles each one folds from - by the names
# cuda/cpp/featurise/fetch.h gives them under the weights directory: LOCALFOLD_WEIGHTS_DIR, else fetch.h's home(),
# ~/.cache/localfold. The 2.1 pair are biohub's ESMFold2.1 releases - the same weights as 2.0 with a retrained
# confidence head - and are OFFERED ALWAYS, like every other model: the worker fetches af3-any-model's blobs on the first
# fold that picks one (ESM-C 6B, int8 as published, is 5.5 GB of it), so only a reader who chooses 2.1 pays for it. The
# 2.0 pair it supersedes is offered only where it is already on disk: LocalFold's own exports (a manifest.json each)
# or the blobs as fetch-weights leaves them (af3am-<blob>/<blob>.bin.zst).
NATIVE_ONLY = {"ef2-fast": (("model-esmfold2-fast-f32", "model-esmc-6b-int8"), ("esmfold2_fast", "esmc")),
               "ef2": (("model-esmfold2-f32", "model-esmc-6b-int8"), ("esmfold2", "esmc")),
               "ef2.1-fast": None,      # (None: always offered, fetched on first use)
               "ef2.1": None,
               # ...and two AlphaFold 3-graph models with no WebGPU bundle (app: NATIVE_AF3_FAMILIES)
               "chai1": None,
               "opendde_v2": None}


_FETCHABLE = None


def fetchable():
    """The models this install's own fetcher can download, from its usage line (`fetch-weights` with no model). 🔴 AN
    ALWAYS-OFFERED MODEL MUST BE ONE THIS BACKEND CAN FETCH: the Metal build's fetcher (colabfold-metal's cpp/) did not
    know opendde_v2, a CUDA-only port, and the page offered it on a Mac all the same - the fold died in the fetch."""
    global _FETCHABLE
    if _FETCHABLE is None:
        path = os.path.join(os.environ.get("LOCALFOLD_FEATURISE_DIR") or os.path.join(REPO, NATIVE, "cpp", "featurise"),
                            "fetch-weights")
        try:
            usage = subprocess.run([path], capture_output=True, text=True, timeout=30)
            text = usage.stdout + usage.stderr
        except (OSError, subprocess.SubprocessError):
            text = ""
        line = next((l for l in text.splitlines() if l.strip().startswith("models:")), "")
        _FETCHABLE = set(re.findall(r"[a-z0-9][a-z0-9_.\-]*", line.split(":", 1)[-1]))
    return _FETCHABLE


def native_models():
    root = os.environ.get("LOCALFOLD_WEIGHTS_DIR") or os.path.expanduser("~/.cache/localfold")
    exported = lambda dirs: dirs and all(os.path.exists(os.path.join(root, d, "manifest.json")) for d in dirs)
    fetched = lambda blobs: all(os.path.exists(os.path.join(root, "af3am-" + b, b + ".bin.zst")) for b in blobs)
    return [family for family, on_disk in NATIVE_ONLY.items()
            if (on_disk is None and family in fetchable()) or (on_disk is not None and (exported(on_disk[0]) or fetched(on_disk[1])))]


def gpu_info():
    """The first GPU as the driver names it - {name, memoryMiB} - or {} where there is none. On a Mac the chip and
    the machine's memory, which its GPU shares."""
    if NATIVE == "metal":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
            memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                        timeout=10).stdout) >> 20
            return {"name": chip or "Apple GPU", "memoryMiB": memory}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {"name": "Apple GPU"}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    name, _, memory = out[0].rpartition(",")
    try:
        return {"name": name.strip(), "memoryMiB": int(memory)}
    except ValueError:
        return {"name": out[0].strip()}


# 🔴 ONE MAILBOX AND ONE SEQUENCE, WHICH IS THE WHOLE BROKER. `EVENTS` is what
# the worker has said, append-only and read by WATERMARK: a caller says what it
# has already applied and gets what came after, so a poll that overlaps another,
# or a page reloaded mid-fold, repeats itself rather than losing anything.
# Nothing is ever removed on read.
EVENTS = []
MAIL_LOCK = threading.Lock()
# ...and notified on every arrival, so a reader's `/down?wait=` returns the moment there is something to
# read rather than on its next poll (a 300 ms poll was most of a warm CUDA fold's click-to-result)
MAIL = threading.Condition(MAIL_LOCK)
# 🔴 AND THE OLDEST EVENTS DO GO, because a session is not one fold: 25 sampler
# frames at a few kilobytes each, several folds deep, is a process that grows
# for as long as the notebook is open. `EVENT_BASE` is how many have been
# dropped, so a watermark keeps meaning the same thing across the drop and a
# reader that has fallen 4,000 events behind is told where the stream now
# starts instead of being handed the wrong ones.
EVENT_BASE = 0
EVENT_CAP = 4000

# 🔴 ONE GPU, ONE FOLD. Two at once is not twice the throughput, it is two
# folds that both take longer against a memory ceiling neither expected. The
# flag is raised when a fold is accepted and lowered by the worker's `result`,
# which is the event that says it has finished in every way a fold can finish -
# including the worker dying, which `Worker._read` turns into one.
FOLDING = {"on": False}
# 🔴 AND A WAY TO END IT FROM THE PAGE. A reader who is done with the runtime
# wants its GPU back, and the worker holds the card for as long as it lives.
# The notebook cell is blocked on the wait below, so setting this ends the cell.
STOPPING = threading.Event()
# 🔴 AND THE MACHINE ITSELF CAN BE RELEASED, WHICH IS NOT THE SAME THING.
# Stopping this service frees the CARD; the Colab VM stays assigned until the
# notebook lets it go, and a reader who pressed Disconnect meant the session.
# `google.colab.runtime.unassign()` is that, and reading its source is what
# made it reachable from here: it is a POST to a plain HTTP address in the
# environment (`TBE_RUNTIME_ADDR`), not a call over the kernel's channel - so
# a subprocess of the cell can do it, which is what this is.
RUNTIME_ADDR = os.environ.get("TBE_RUNTIME_ADDR")


def unassign_runtime():
    """Hand the Colab machine back. False where there is no machine to hand."""
    if not RUNTIME_ADDR:
        return False
    try:
        request = urllib.request.Request(f"http://{RUNTIME_ADDR}/unassign",
                                         data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status == 200
    except Exception as cause:                                # noqa: BLE001
        print(f"the runtime refused to unassign: {cause}", flush=True)
        return False


def push_event(event):
    """One event into the mailbox, stamped with its arrival beside the worker's own `at`."""
    global EVENT_BASE
    event["got"] = int(time.time() * 1000)
    with MAIL_LOCK:
        EVENTS.append(event)
        if event.get("kind") == "result":
            FOLDING["on"] = False
        if len(EVENTS) > EVENT_CAP:
            drop = len(EVENTS) - EVENT_CAP // 2
            del EVENTS[:drop]
            EVENT_BASE += drop
        MAIL.notify_all()


class Worker:
    """python/localfold/worker.py, started on its first fold and kept for the next.

    🔴 ITS LINES ARE EVENTS, ITS SEQ IS ITS OWN. The worker prints one bridge
    event per line; they are numbered here, so the reader's sort-by-seq holds.
    `LOCALFOLD_WORKER` stands a stub in for it, which is how
    tools/check-native-bridge.py and tools/check-model-pending.py test this path
    with no card (tools/stub_worker.py).
    """

    def __init__(self):
        self.proc = None
        self.seq = 0
        self.lock = threading.Lock()

    def _start(self):
        worker = (os.environ.get("LOCALFOLD_WORKER") or os.environ.get("LOCALFOLD_CUDA_WORKER")
                  or os.path.join(HERE, "worker.py"))
        # (its own process group, so a Stop takes its featurisers and model servers with it: Linux's prctl does
        # that for each child, and macOS has none)
        self.proc = subprocess.Popen(
            [sys.executable, worker],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        try:
            for line in proc.stdout:
                try:
                    event = json.loads(line, parse_constant=_reject_non_finite)
                except ValueError as cause:
                    if line.strip():
                        with MAIL_LOCK:
                            folding = FOLDING["on"]
                        if folding:
                            with self.lock:
                                seq = self.seq
                                self.seq += 1
                            push_event({
                                "kind": "result",
                                "seq": seq,
                                "at": int(time.time() * 1000),
                                "payload": {"error": f"malformed worker output: {cause}"},
                            })
                    continue
                if not isinstance(event, dict):
                    with MAIL_LOCK:
                        folding = FOLDING["on"]
                    if folding:
                        with self.lock:
                            seq = self.seq
                            self.seq += 1
                        push_event({
                            "kind": "result",
                            "seq": seq,
                            "at": int(time.time() * 1000),
                            "payload": {"error": "malformed worker output: event must be an object"},
                        })
                    continue
                if event.get("kind") in ("ready", "cuda-ready"):
                    continue
                with self.lock:
                    event["seq"] = self.seq
                    self.seq += 1
                push_event(event)
        finally:
            # ...a worker that died mid-fold (or failed mid-read) must still end the fold.
            with MAIL_LOCK:
                folding = FOLDING["on"]
            if folding and proc is self.proc:
                with self.lock:
                    seq = self.seq
                    self.seq += 1
                push_event({"kind": "result", "seq": seq, "at": int(time.time() * 1000),
                            "payload": {"error": "the native worker exited"}})

    def fold(self, payload):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()

    def stop(self):
        """A native binary cannot be interrupted from outside it: the worker goes, and
        the next fold starts a new one."""
        with self.lock:
            proc, self.proc = self.proc, None
        if proc is not None:
            kill_group(proc)
        push_event({"kind": "result", "seq": self.seq, "at": int(time.time() * 1000),
                    "payload": {"error": "stopped"}})


def kill_group(proc):
    """The worker and every process it started (its own session: see Worker._start)."""
    import signal
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        proc.kill()


def serve(port, token, host="127.0.0.1", worker=None, gpu=None, local=False):
    gpu = gpu or {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=SITE, **kw)

        # 🔴 NO-STORE ON THE PAGE'S OWN FILES, as tools/serve.py sends and for
        # the reason CLAUDE.md gives: SimpleHTTPRequestHandler sends no cache
        # headers, so Chrome caches every ES module heuristically, and a
        # reader's page holding last week's native-bridge.js talking to this
        # week's broker is a fold that fails on the wire format.
        def end_headers(self):
            self.send_header("Cache-Control", "no-store, must-revalidate")
            super().end_headers()

        def log_message(self, *a):
            pass

        def _cors(self):
            # (not for a local or unauthenticated server: its page is same-origin, and the wildcard would let any other page read it)
            if local or token is None:
                return
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers",
                             "content-type, x-localfold-token")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, code, payload):
            body = json.dumps(_sanitize_json(payload), allow_nan=False).encode()
            # 🔴 COMPRESSED, BECAUSE ON COLAB THIS CROSSES THE INTERNET. A
            # finished fold's result is megabytes of JSON and a trajectory frame
            # a PDB's worth of text; gzip takes them 2.5x and 4-5x at its
            # fastest level. Only where the client asked (a browser always does;
            # urllib does not) and only for a body worth it.
            gzipped = len(body) > 65536 and "gzip" in self.headers.get("Accept-Encoding", "")
            if gzipped:
                import gzip
                body = gzip.compress(body, compresslevel=1)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if gzipped:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            if token is None:           # (a local server started without one: the reader's own machine, on loopback)
                return True
            given = self.headers.get("X-LocalFold-Token", "")
            if not given:
                query = urllib.parse.urlparse(self.path).query
                given = urllib.parse.parse_qs(query).get("t", [""])[0]
            return hmac.compare_digest(given, token)

        def _host_allowed(self):
            if not local and token is not None:
                return True
            hosts = self.headers.get_all("Host") or []
            if len(hosts) != 1:
                return False
            host_header = hosts[0].strip()
            if not host_header or any(ch.isspace() for ch in host_header):
                return False
            try:
                parsed = urllib.parse.urlparse(f"http://{host_header}")
                parsed_port = parsed.port
            except ValueError:
                return False
            if (
                parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.params
                or parsed.query
                or parsed.fragment
                or not parsed.hostname
                or parsed.netloc != host_header
                or host_header.endswith(":")
            ):
                return False
            bound_port = self.server.server_address[1]
            effective_port = parsed_port if parsed_port is not None else 80
            return _is_loopback(parsed.hostname) and effective_port == bound_port

        def do_OPTIONS(self):
            if not self._host_allowed():
                return self._json(403, {"error": "invalid host"})
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _since(self):
            asked = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                return max(0, int(asked.get("since", ["0"])[0]))
            except (ValueError, OverflowError):
                return 0

        def do_GET(self):
            if not self._host_allowed():
                return self._json(403, {"error": "invalid host"})
            route = urllib.parse.urlparse(self.path).path
            if route in ("/down", "/health") and not self._authorised():
                return self._json(403, {"error": "token"})
            # 🔴 A WATERMARK, NOT A QUEUE THE READER DRAINS. Two polls can
            # overlap and a page can be re-created by a reload, so nothing is
            # ever removed on read: `since` is what the caller has already
            # applied, which makes a repeated poll idempotent.
            if route == "/down":
                asked = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                # 🔴 `head=1` IS THE WATERMARK WITHOUT THE STREAM. A reader
                # opening a fold needs to know where the stream stands so it
                # can ignore the last fold's events - and asking with `since=0`
                # hands it every frame of the last fold to throw away.
                if asked.get("head", [""])[0] == "1":
                    with MAIL_LOCK:
                        return self._json(200, {"events": [], "n": EVENT_BASE + len(EVENTS),
                                                "folding": FOLDING["on"]})
                since = self._since()
                # `wait=MS` (at most ten seconds): held until there is an event past `since`, so the reader
                # need not poll
                raw_wait = asked.get("wait", ["0"])[0]
                if raw_wait.isascii() and raw_wait.isdigit():
                    try:
                        wait = min(int(raw_wait), 10000) / 1000
                    except (ValueError, OverflowError):
                        wait = 0
                else:
                    wait = 0
                with MAIL_LOCK:
                    if wait:
                        MAIL.wait_for(lambda: EVENT_BASE + len(EVENTS) > since, timeout=wait)
                    first = max(0, since - EVENT_BASE)
                    events = EVENTS[first:]
                    n = EVENT_BASE + len(EVENTS)
                    folding = FOLDING["on"]
                # `from` says where the answer actually starts, which is only
                # different from `since` for a caller that fell behind the cap.
                return self._json(200, {"events": events, "n": n, "waits": True,
                                        "from": EVENT_BASE + first, "folding": folding})
            if route == "/health":
                with MAIL_LOCK:
                    folding = FOLDING["on"]
                return self._json(200, {"ok": True, "busy": folding,
                                        # ...so the page can say whether
                                        # Disconnect releases the MACHINE or
                                        # only stops the service on it.
                                        "colabRuntime": bool(RUNTIME_ADDR),
                                        # ...or the reader's own machine (`localfold serve`): the page then offers
                                        # no Disconnect - its Stop ends a fold, and Ctrl-C ends the server
                                        "local": local,
                                        "backends": ["native"] if worker is not None else [],
                                        # (which native port folds: cuda/ or metal/)
                                        "native": NATIVE if worker is not None else None,
                                        # ...and the models it folds that the page's own WebGPU does not: biohub's
                                        # released ESMFold2-Fast and ESMFold2, from local exports (metal/dev/METAL.md)
                                        "models": native_models() if worker is not None else [],
                                        "gpu": gpu})
            return super().do_GET()

        def list_directory(self, path):
            self.send_error(403, "directory listing disabled")
            return None

        def _static_path_allowed(self):
            raw = self.path.split("?", 1)[0].split("#", 1)[0]
            if not raw.startswith("/") or raw.startswith("//"):
                return False
            decoded = urllib.parse.unquote(raw)
            if "\x00" in decoded or "\\" in decoded or ";" in decoded:
                return False
            parts = [part for part in decoded.split("/") if part]
            if any(part.startswith(".") or part == ".." for part in parts):
                return False
            if not parts:
                rel = "index.html"
            elif (len(parts) == 1 and parts[0] in STATIC_FILES) or (len(parts) >= 2 and parts[0] in STATIC_DIRS):
                rel = os.path.join(*parts)
            else:
                return False
            site_real = os.path.realpath(self.directory)
            candidate = os.path.realpath(os.path.join(site_real, rel))
            try:
                if os.path.commonpath([site_real, candidate]) != site_real:
                    return False
            except ValueError:
                return False
            if os.path.isdir(candidate):
                return False
            translated = os.path.realpath(self.translate_path(self.path))
            if not parts:
                if translated not in (site_real, candidate):
                    return False
            elif translated != candidate:
                return False
            return True

        def send_head(self):
            if not self._host_allowed() or not self._static_path_allowed():
                self.send_error(403, "Forbidden")
                return None
            return super().send_head()

        def _origin_allowed(self):
            if not local and token is not None:
                return True
            if not self._host_allowed():
                return False
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                return False
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True
            try:
                parsed = urllib.parse.urlparse(origin)
            except ValueError:
                return False
            host_header = (self.headers.get("Host") or "").strip().lower()
            return (
                bool(host_header)
                and parsed.scheme in ("http", "https")
                and not parsed.path
                and not parsed.params
                and not parsed.query
                and not parsed.fragment
                and parsed.netloc.lower() == host_header
            )

        def _content_length(self):
            transfer_encodings = self.headers.get_all("Transfer-Encoding") or []
            raw_values = self.headers.get_all("Content-Length") or []
            if transfer_encodings:
                if raw_values:
                    raise ValueError("Transfer-Encoding with Content-Length is not allowed")
                raise _NotImplementedError("Transfer-Encoding is not supported")
            if not raw_values:
                return 0
            if len(raw_values) > 1:
                raise ValueError("duplicate Content-Length")
            raw_length = raw_values[0].strip(" \t")
            if not (raw_length and raw_length.isascii() and raw_length.isdigit()):
                raise ValueError("invalid Content-Length")
            if len(raw_length.lstrip("0")) > 18:
                raise _PayloadTooLarge(f"request body exceeds {MAX_BODY} bytes")
            length = int(raw_length)
            if length > MAX_BODY:
                raise _PayloadTooLarge(f"request body exceeds {MAX_BODY} bytes")
            return length

        def _body(self, length):
            return json.loads(self.rfile.read(length) or b"{}", parse_constant=_reject_non_finite)

        def do_POST(self):
            if not self._host_allowed():
                return self._json(403, {"error": "invalid host"})
            route = urllib.parse.urlparse(self.path).path
            if route != "/in":
                return self._json(404, {"error": "no such route"})
            if not self._authorised():
                return self._json(403, {"error": "token"})
            if not self._origin_allowed():
                return self._json(403, {"error": "cross-origin request refused"})
            try:
                length = self._content_length()
            except _NotImplementedError as cause:
                self.close_connection = True
                return self._json(501, {"error": str(cause)})
            except _PayloadTooLarge as cause:
                self.close_connection = True
                return self._json(413, {"error": str(cause)})
            except ValueError as cause:
                self.close_connection = True
                return self._json(400, {"error": str(cause)})
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            try:
                body = self._body(length)
            except ValueError as cause:
                return self._json(400, {"error": f"not JSON: {cause}"})
            if not isinstance(body, dict):
                return self._json(400, {"error": "JSON body must be an object"})
            op = body.get("op")
            # 🔴 SHUTDOWN ENDS THE SERVICE - the worker, the card it holds and
            # this process - so it is answered here, after the answer has been
            # written, and the machine is handed back on the way out (main).
            if op == "shutdown":
                self._json(200, {"ok": True, "stopping": True,
                                 "unassign": bool(RUNTIME_ADDR)})
                threading.Thread(target=lambda: (time.sleep(0.3),
                                                 STOPPING.set()), daemon=True).start()
                return None
            if op == "stop":
                if worker is not None and FOLDING["on"]:
                    worker.stop()
                return self._json(200, {"ok": True})
            if op != "fold":
                return self._json(400, {"error": f'unknown op "{op}"'})
            if worker is None:
                return self._json(400, {"error": "this runtime has no native backend"})
            with MAIL_LOCK:
                if FOLDING["on"]:
                    return self._json(429, {"error": "one GPU, one fold: try again"})
                FOLDING["on"] = True
            started = False
            try:
                worker.fold(body.get("payload") or {})
                started = True
            finally:
                if not started:
                    with MAIL_LOCK:
                        FOLDING["on"] = False
            return self._json(200, {"ok": True, "backend": NATIVE})

    # 🔴 LOOPBACK, NOT EVERY INTERFACE. The tunnel client runs on this same
    # machine and reaches the port over 127.0.0.1, so binding wider buys
    # nothing and offers the runtime's own network a GPU with an HTTP API on
    # it. `--host 0.0.0.0` is there for whoever has a reason; the default has
    # none.
    family = _address_family(host)

    class _Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
        address_family = family

    return _Server((host, port), Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8710)
    parser.add_argument("--token", default=None,
                        help="the shared secret; one is generated when absent - except with --local, which needs none")
    parser.add_argument("--host", default="127.0.0.1",
                        help="what to bind; the tunnel reaches loopback")
    parser.add_argument("--native", "--cuda", dest="native", action="store_true",
                        help="offer this machine's native backend: metal/ on a Mac, cuda/ elsewhere (built: "
                             "metal/build.sh, cuda/build.sh); --cuda is its old name")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--local", action="store_true",
                        help="this is the reader's own machine (localfold serve): no token unless --token names one,"
                             " and the page offers no Disconnect")
    arguments = parser.parse_args()
    if arguments.token is not None and not arguments.token.strip():
        parser.error("--token must not be empty")
    if not 0 <= arguments.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    # 🔴 A LOCAL SERVER TAKES NO TOKEN, BY CHOICE: on the reader's own machine the link stays plain
    # (http://127.0.0.1:8710/index.html?backend=native). Anything else on this machine that can reach loopback - a
    # page open in the browser included - can then ask it for a fold; Colab's port or any non-loopback bind is
    # reachable from outside, so it keeps a token.
    loopback_only = arguments.local and _is_loopback(arguments.host)
    token = arguments.token or (None if loopback_only else secrets.token_urlsafe(24))
    worker = Worker() if arguments.native else None
    gpu = gpu_info()
    httpd = serve(arguments.port, token, arguments.host, worker, gpu, local=loopback_only)
    bound_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"serving {SITE} on {arguments.host}:{bound_port}"
          + (" · Disconnect will release this Colab machine" if RUNTIME_ADDR
             else " · Ctrl-C stops it" if loopback_only
             else " · no Colab runtime here, Disconnect stops the service"),
          flush=True)
    # One line, machine-readable, for the notebook cell that prints the handle.
    print("BACKEND " + json.dumps({"token": token, "gpu": gpu}), flush=True)
    display_host = "127.0.0.1" if arguments.host in ("0.0.0.0", "") else ("::1" if arguments.host == "::" else arguments.host)
    url_host = f"[{display_host}]" if ":" in display_host else display_host
    url = f"http://{url_host}:{bound_port}/index.html?backend=native" + (f"&t={token}" if token else "")
    print(f"open {url}", flush=True)
    if arguments.open:
        import webbrowser
        webbrowser.open(url)
    try:
        # Woken by Ctrl-C, or by a reader pressing Disconnect - see STOPPING.
        while not STOPPING.wait(timeout=3600):
            pass
        print("stopped by the page", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if worker is not None and worker.proc is not None:
            kill_group(worker.proc)
        # 🔴 THE WORKER FIRST, THE MACHINE SECOND. Unassigning pulls the VM
        # out from under this process, so anything that has to happen on the
        # way out has to have happened already.
        if STOPPING.is_set() and unassign_runtime():
            print("the Colab runtime has been unassigned", flush=True)


if __name__ == "__main__":
    main()
