# Note: tests written by Claude

import io
import logging
import textwrap

import pandas as pd
import pytest

from cdk.instruments.platemap import (
    VALID_TYPES,
    load_platemap,
    merge_platemap,
)

REQUIRED_COLUMNS = ["Well", "Date", "Experiment", "Name", "Type"]


def _csv(content: str) -> io.StringIO:
    return io.StringIO(textwrap.dedent(content).strip())


VALID_CSV = """\
    Well,Date,Experiment,Name,Type
    A1,2026-01-01,Exp1,Sample1,Sample
    A2,2026-01-01,Exp1,Ctrl1,Positive Control
"""


# ---------------------------------------------------------------------------
# Format handling
# ---------------------------------------------------------------------------


def test_loads_from_stringio():
    df = load_platemap(_csv(VALID_CSV))
    assert len(df) == 2


def test_loads_from_csv(tmp_path):
    p = tmp_path / "platemap.csv"
    p.write_text(textwrap.dedent(VALID_CSV).strip())
    df = load_platemap(p)
    assert len(df) == 2


def test_loads_from_tsv(tmp_path):
    p = tmp_path / "platemap.tsv"
    tsv = textwrap.dedent(VALID_CSV).strip().replace(",", "\t")
    p.write_text(tsv)
    df = load_platemap(p)
    assert len(df) == 2


def test_raises_on_unsupported_extension(tmp_path):
    p = tmp_path / "platemap.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported platemap format"):
        load_platemap(p)


def test_strips_unnamed_columns():
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type,Unnamed: 0
        A1,2026-01-01,Exp1,Sample1,Sample,0
    """
    )
    df = load_platemap(csv)
    assert not any(col.startswith("Unnamed:") for col in df.columns)


# ---------------------------------------------------------------------------
# Column validation
# ---------------------------------------------------------------------------


def test_raises_on_missing_required_columns():
    csv = _csv(
        """\
        Well,Date,Experiment
        A1,2026-01-01,Exp1
    """
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_platemap(csv)


def test_error_message_lists_missing_columns():
    csv = _csv(
        """\
        Well,Date
        A1,2026-01-01
    """
    )
    with pytest.raises(ValueError) as exc_info:
        load_platemap(csv)
    msg = str(exc_info.value)
    assert "Experiment" in msg
    assert "Name" in msg
    assert "Type" in msg


# ---------------------------------------------------------------------------
# Well normalization
# ---------------------------------------------------------------------------


def test_strips_colon_from_well():
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1:,2026-01-01,Exp1,Sample1,Sample
        B2:,2026-01-01,Exp1,Sample2,Sample
    """
    )
    df = load_platemap(csv)
    assert list(df["Well"]) == ["A1", "B2"]


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------


def test_date_column_parsed_as_timestamp():
    df = load_platemap(_csv(VALID_CSV))
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])


def test_bare_yyyymmdd_integer_date_is_a_date_not_nanoseconds():
    """A date written as 20260416 reads as int64, and to_datetime takes a
    numeric column for nanoseconds since epoch -- so this used to load as
    1970-01-01 00:00:00.020260416, and pass validation, because that is a
    perfectly good datetime64."""
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,20260416,Exp1,Sample1,Sample
        A2,20260416,Exp1,Ctrl1,Positive Control
    """
    )

    df = load_platemap(csv)

    assert df["Date"].iloc[0] == pd.Timestamp("2026-04-16")


def test_numeric_date_column_with_a_gap_keeps_the_gap():
    """A missing date makes the column float64; rendering it back to digits
    must not turn the gap into the string "nan" or the date into
    "20260416.0"."""
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,20260416,Exp1,Sample1,Sample
        A2,,Exp1,Ctrl1,Positive Control
    """
    )

    df = load_platemap(csv)

    assert df["Date"].iloc[0] == pd.Timestamp("2026-04-16")
    assert pd.isna(df["Date"].iloc[1])


@pytest.mark.parametrize(
    "written,expected",
    [
        ("2026-04-16", "2026-04-16"),
        ("04/16/2026", "2026-04-16"),
        ("2026-04-16 13:45:00", "2026-04-16 13:45:00"),
    ],
)
def test_string_date_formats_are_unaffected(written, expected):
    csv = _csv(
        f"""\
        Well,Date,Experiment,Name,Type
        A1,{written},Exp1,Sample1,Sample
    """
    )

    df = load_platemap(csv)

    assert df["Date"].iloc[0] == pd.Timestamp(expected)


def test_raises_on_unparseable_date():
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,not-a-date,Exp1,Sample1,Sample
    """
    )
    with pytest.raises(ValueError, match="Date.*could not be parsed"):
        load_platemap(csv)


# ---------------------------------------------------------------------------
# Type validation
# ---------------------------------------------------------------------------


def test_no_warning_for_valid_types(caplog):
    csv = _csv(
        f"""\
        Well,Date,Experiment,Name,Type
        {"".join(f"A{i+1},2026-01-01,Exp1,S{i},{t}\n" for i, t in enumerate(VALID_TYPES))}
    """
    )
    with caplog.at_level(logging.WARNING, logger="cdk.instruments.platemap"):
        load_platemap(csv)
    assert not caplog.records


def test_warning_for_invalid_type(caplog):
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,2026-01-01,Exp1,Sample1,Unknown
    """
    )
    with caplog.at_level(logging.WARNING, logger="cdk.instruments.platemap"):
        load_platemap(csv)
    assert any("unexpected values" in r.message for r in caplog.records)


def test_returns_dataframe_despite_invalid_type():
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,2026-01-01,Exp1,Sample1,Unknown
    """
    )
    df = load_platemap(csv)
    assert len(df) == 1
    assert df.iloc[0]["Type"] == "Unknown"


# ---------------------------------------------------------------------------
# Trailing empty rows (spreadsheet export artifact)
# ---------------------------------------------------------------------------


def test_drops_trailing_empty_rows_from_real_tsv():
    from pathlib import Path

    path = Path(__file__).parents[2] / "test_data/platemap/extra-rows.tsv"
    df = load_platemap(path)
    assert len(df) == 56
    assert df["Well"].notna().all()


def test_drops_empty_well_rows_from_stringio():
    csv = _csv(
        """\
        Well,Date,Experiment,Name,Type
        A1,2026-01-01,Exp1,Sample1,Sample
        ,,,,
        ,,,,
    """
    )
    df = load_platemap(csv)
    assert len(df) == 1
    assert list(df["Well"]) == ["A1"]


# ---------------------------------------------------------------------------
# merge_platemap
# ---------------------------------------------------------------------------


def _data(wells, value=1.0):
    """Minimal reader output: one row per well."""
    return pd.DataFrame({"Well": list(wells), "Data": [value] * len(wells)})


def _platemap(wells):
    return load_platemap(
        _csv(
            "Well,Date,Experiment,Name,Type\n"
            + "\n".join(
                f"{w},2026-01-01,Exp1,S{i},Sample" for i, w in enumerate(wells)
            )
        )
    )


def test_merge_adds_platemap_columns_to_matching_wells():
    merged = merge_platemap(_data(["A1", "A2"]), _platemap(["A1", "A2"]))

    assert len(merged) == 2
    assert set(merged["Name"]) == {"S0", "S1"}


def test_merge_drops_wells_absent_from_the_platemap(caplog):
    """A reader scans wells the experiment does not use; they are not rows
    with missing metadata, they are not part of the experiment."""
    with caplog.at_level(logging.WARNING):
        merged = merge_platemap(
            _data(["A1", "A2", "D4"]), _platemap(["A1", "A2"])
        )

    assert sorted(merged["Well"]) == ["A1", "A2"]
    assert "D4" in caplog.text
    assert "dropped" in caplog.text.lower()


def test_merge_raises_when_the_two_share_no_wells():
    """The "A1" vs "A01" mistake. An empty frame is the least useful way to
    report it, so name both conventions instead."""
    with pytest.raises(ValueError, match="share no wells"):
        merge_platemap(_data(["A1", "A2"]), _platemap(["A01", "A02"]))


def test_no_overlap_error_shows_both_naming_conventions():
    with pytest.raises(ValueError) as excinfo:
        merge_platemap(_data(["A1"]), _platemap(["A01"]))

    message = str(excinfo.value)
    assert "data: A1" in message and "platemap: A01" in message


def test_merge_of_empty_data_is_not_a_naming_mismatch():
    """No rows to lose, so nothing to complain about -- the guard is for a
    frame that HAD rows and would keep none."""
    merged = merge_platemap(_data([]), _platemap(["A1"]))

    assert len(merged) == 0


def test_merge_ignores_platemap_wells_the_data_lacks():
    """Describing a well the reader did not report is not an error."""
    merged = merge_platemap(_data(["A1"]), _platemap(["A1", "Z9"]))

    assert sorted(merged["Well"]) == ["A1"]


def test_merge_requires_a_well_column():
    with pytest.raises(ValueError, match="missing required column"):
        merge_platemap(pd.DataFrame({"Data": [1.0]}), _platemap(["A1"]))


def test_merge_skips_when_the_data_already_carries_platemap_columns(caplog):
    data = _data(["A1", "D4"]).assign(Name="preexisting")

    with caplog.at_level(logging.WARNING):
        merged = merge_platemap(data, _platemap(["A1"]))

    # Skipped entirely, so nothing is dropped and no columns are added.
    assert sorted(merged["Well"]) == ["A1", "D4"]
    assert "Type" not in merged.columns
    assert "skipping merge" in caplog.text
