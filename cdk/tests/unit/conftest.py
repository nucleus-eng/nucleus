"""Fixtures shared across the unit tests.

``serve_directory`` is here rather than in one test package because remote
loading is exercised from several: the plate-reader loaders, the platemap
reader, and the cdk.lib.remote helpers underneath both.
"""

import http.server
import threading
from pathlib import Path

import pytest


class _RequestLog(list):
    """Every request the server handled, as (path, User-Agent) pairs."""


def _handler_class(log: _RequestLog, directory: str):
    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def do_GET(self):
            log.append((self.path, self.headers.get("User-Agent", "")))
            super().do_GET()

        def log_message(self, *args):
            pass

    return _Handler


@pytest.fixture(scope="module")
def serve_directory():
    """Serve a directory over HTTP on localhost for the duration of a module.

    Yields a factory: ``serve_directory(path) -> (base_url, request_log)``.
    Tests use a real server rather than a stubbed opener so the whole fetch
    path, headers included, is exercised.
    """
    servers = []

    def start(directory: Path | str) -> tuple[str, _RequestLog]:
        log = _RequestLog()
        handler = _handler_class(log, str(directory))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}", log

    yield start

    for server in servers:
        server.shutdown()
        server.server_close()
