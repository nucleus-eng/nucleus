"""Reading a data file that may live on a server rather than on disk.

A data file is either a local path or a URL, and the two disagree about how the
bytes are obtained and about what the file is called. The non-obvious rule is
that a URL has to stay a **string**: ``Path()`` collapses the ``//`` in the
scheme and turns it into a relative path that does not exist. So every helper
here takes ``str | Path`` and branches on ``is_url``.

Only ``http`` and ``https`` URLs are supported; object-store schemes such as
``s3://`` would need an fsspec-backed opener.
"""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator
from urllib.parse import urlparse

# Sent with every HTTP(S) fetch. A browser-like User-Agent is required to
# avoid being rejected by the server. This is the same header pandas forwards
# when it reads a URL itself via storage_options=.
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

_SUPPORTED_SCHEMES = ("http", "https")


def is_url(path: str | Path) -> bool:
    """Whether ``path`` is a URL rather than a local path."""
    return isinstance(path, str) and "://" in path


def as_source(path: str | Path) -> str | Path:
    """``path`` ready to be carried around: a URL stays a str, else a Path."""
    return path if is_url(path) else Path(path)


def source_name(path: str | Path) -> str:
    """The file name at the end of ``path``, without any URL query string."""
    if is_url(path):
        return Path(urlparse(path).path).name
    return Path(path).name


def source_suffix(path: str | Path) -> str:
    """The lower-cased extension of ``path`` (e.g. ``".xlsx"``)."""
    return Path(source_name(path)).suffix.lower()


def _fetch(url: str) -> bytes:
    """The body of ``url``, fetched with the headers the server expects."""
    scheme = urlparse(url).scheme
    if scheme not in _SUPPORTED_SCHEMES:
        raise ValueError(
            f"Cannot read {scheme}:// URLs. Supported: "
            f"{', '.join(_SUPPORTED_SCHEMES)}."
        )
    # Imported here rather than at module scope: urllib.request drags in ssl,
    # socket, http.client and email (~25 ms), which every local-only import of
    # this module would otherwise pay for.
    from urllib.request import Request, urlopen

    with urlopen(Request(url, headers=HTTP_HEADERS)) as response:
        return response.read()


@contextmanager
def open_binary(path: str | Path) -> Iterator[BinaryIO]:
    """``path`` open for reading as bytes, whether it is local or a URL.

    A URL is read into memory first: the response stream is not seekable, and
    openpyxl and pandas both seek. Use ``read_text`` when the whole file is
    wanted as text -- it skips the intermediate buffer.
    """
    if is_url(path):
        yield io.BytesIO(_fetch(path))
        return

    with open(path, "rb") as handle:
        yield handle


def read_text(
    path: str | Path,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> str:
    """The text content of ``path``, whether it is local or a URL."""
    if is_url(path):
        return _fetch(path).decode(encoding, errors=errors)

    return Path(path).read_text(encoding=encoding, errors=errors)
