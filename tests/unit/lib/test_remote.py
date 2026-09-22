"""Tests for the local-path-or-URL rules in cdk.lib.remote."""

from pathlib import Path

import pytest

from cdk.lib import remote


def test_is_url_only_for_strings_with_a_scheme():
    assert remote.is_url("https://host/data/plate.txt")
    assert remote.is_url("s3://bucket/plate.txt")
    assert not remote.is_url("/data/plate.txt")
    assert not remote.is_url(Path("/data/plate.txt"))


def test_as_source_keeps_a_url_a_string():
    # Path() would collapse the "//" in the scheme.
    url = "https://host/data/plate.txt"
    assert remote.as_source(url) == url
    assert remote.as_source("/data/plate.txt") == Path("/data/plate.txt")


def test_source_name_is_the_last_segment_only():
    # Not the whole URL: that would be a nested relative path whose parent
    # directories do not exist, and a write alongside it would fail.
    assert remote.source_name("https://host:8443/d/plate.zarr") == "plate.zarr"


def test_source_name_drops_the_query_string():
    assert (
        remote.source_name("https://host/data/plate.txt?token=abc")
        == "plate.txt"
    )


def test_source_name_of_a_local_path_however_it_is_spelled():
    assert remote.source_name(Path("/data/runs/plate.zarr")) == "plate.zarr"
    assert remote.source_name("/data/runs/plate.zarr") == "plate.zarr"


def test_source_suffix_is_lowercased_and_query_free():
    assert remote.source_suffix("https://host/d/PLATE.TXT?x=1") == ".txt"
    assert remote.source_suffix("/data/plate.xlsx") == ".xlsx"


def test_unsupported_scheme_names_the_scheme_and_the_alternatives():
    with pytest.raises(ValueError, match="Cannot read s3:// URLs"):
        with remote.open_binary("s3://bucket/plate.txt"):
            pass


def test_unsupported_scheme_is_rejected_by_read_text_too():
    with pytest.raises(ValueError, match="Cannot read s3:// URLs"):
        remote.read_text("s3://bucket/plate.txt")


def test_read_text_of_a_local_file(tmp_path):
    target = tmp_path / "plate.txt"
    target.write_text("Software Version\t3.11\n")
    assert remote.read_text(target) == "Software Version\t3.11\n"


def test_read_text_replaces_undecodable_bytes(tmp_path):
    target = tmp_path / "plate.txt"
    target.write_bytes(b"Reader\t\xff\n")
    assert remote.read_text(target) == "Reader\t�\n"


@pytest.fixture(scope="module")
def served(serve_directory, tmp_path_factory):
    """(base_url, request_log) for a directory holding one small file."""
    directory = tmp_path_factory.mktemp("remote")
    (directory / "plate.txt").write_text("Software Version\t3.11\n")
    return serve_directory(directory)


def test_read_text_over_http(served):
    base_url, _ = served
    assert (
        remote.read_text(f"{base_url}/plate.txt") == "Software Version\t3.11\n"
    )


def test_open_binary_over_http_is_seekable(served):
    # openpyxl seeks inside the zip, so the URL branch cannot hand back the
    # raw response stream.
    base_url, _ = served
    with remote.open_binary(f"{base_url}/plate.txt") as handle:
        assert handle.read() == b"Software Version\t3.11\n"
        handle.seek(0)
        assert handle.read(8) == b"Software"


def test_http_fetches_carry_the_browser_user_agent(served):
    base_url, requests = served
    requests.clear()
    remote.read_text(f"{base_url}/plate.txt")
    with remote.open_binary(f"{base_url}/plate.txt"):
        pass
    assert [ua for _, ua in requests] == [
        remote.HTTP_HEADERS["User-Agent"]
    ] * 2
