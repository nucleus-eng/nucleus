"""Loading plate-reader data and platemaps from a URL.

The files are served over a real HTTP server on localhost (the shared
``serve_directory`` fixture), so these exercise the whole fetch path, headers
included, rather than a stubbed opener. Each test asserts the URL load matches
the equivalent local load.
"""

from pathlib import Path

import pytest

from cdk.instruments.platemap import load_platemap
from cdk.instruments.platereader import load_platereader_data
from cdk.lib.remote import HTTP_HEADERS

DATA = Path(__file__).parents[3] / "test_data" / "platereader"

TXT = "biotek/bnext/cytation3_gfp.txt"
PLATEMAP = "biotek/bnext/cytation3_gfp_platemap.csv"
XLSX = "biotek/pH/calibration.xlsx"


@pytest.fixture(scope="module")
def served(serve_directory):
    """(base_url, request_log) for the plate-reader test data directory."""
    return serve_directory(DATA)


@pytest.fixture(scope="module")
def server_url(served):
    return served[0]


def assert_same_blocks(remote, local):
    assert len(remote) == len(local)
    for r, l in zip(remote, local):
        assert r.format == l.format
        assert r.data.equals(l.data)


def test_txt_over_http_matches_the_local_load(server_url):
    assert_same_blocks(
        load_platereader_data(f"{server_url}/{TXT}"),
        load_platereader_data(DATA / TXT),
    )


def test_xlsx_over_http_matches_the_local_load(server_url):
    assert_same_blocks(
        load_platereader_data(f"{server_url}/{XLSX}"),
        load_platereader_data(DATA / XLSX),
    )


def test_source_file_keeps_the_url(server_url):
    url = f"{server_url}/{TXT}"
    assert load_platereader_data(url).source_file == url


def test_platemap_url_is_merged(server_url):
    remote = load_platereader_data(
        f"{server_url}/{TXT}", platemap_file=f"{server_url}/{PLATEMAP}"
    )
    local = load_platereader_data(DATA / TXT, platemap_file=DATA / PLATEMAP)

    assert remote.platemap.equals(local.platemap)
    assert_same_blocks(remote, local)


def test_load_platemap_from_url(server_url):
    assert load_platemap(f"{server_url}/{PLATEMAP}").equals(
        load_platemap(DATA / PLATEMAP)
    )


def test_loader_is_picked_from_the_url_path_not_the_query_string(server_url):
    # A signed URL carries a query string; the ".txt" still has to be found.
    result = load_platereader_data(f"{server_url}/{TXT}?token=abc123")
    assert len(result) > 0


def test_unregistered_extension_reports_the_url_extension(server_url):
    with pytest.raises(ValueError, match="extension '.zip'"):
        load_platereader_data(f"{server_url}/plate.zip")


def test_fetches_carry_the_browser_user_agent(served):
    server_url, requests = served
    requests.clear()
    load_platereader_data(f"{server_url}/{TXT}")
    assert requests
    assert all(ua == HTTP_HEADERS["User-Agent"] for _, ua in requests)
