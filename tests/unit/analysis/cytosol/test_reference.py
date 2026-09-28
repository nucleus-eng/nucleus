"""Tests for the reference core: select_window, compute_reference_values,
combine_with_reference.

These pin the three behavior changes the unified core introduced --
mean-of-well-means, per-well window ends, and a left join that preserves
row count -- plus the per_timepoint knob.
"""

import operator

import numpy as np
import pandas as pd
import pytest

from cdk.analysis.cytosol.reference import (
    combine_with_reference,
    compute_reference_values,
    compute_window_means,
    select_window,
)
from cdk.instruments.platemap import PlatemapColumn
from cdk.instruments.platereader.constants import (
    MetadataColumn,
    PlateReaderDataColumn,
)

WELL = PlateReaderDataColumn.WELL
READ = PlateReaderDataColumn.READ
TIME = PlateReaderDataColumn.TIME
DATA = PlateReaderDataColumn.DATA
NAME = "Name"


def _kinetic(wells, hours=4, value=lambda w, h: 1.0, name="Blank"):
    """Long-form kinetic frame: one row per well per hour."""
    rows = []
    for w in wells:
        for h in range(hours):
            rows.append(
                {
                    WELL: w,
                    READ: "GFP",
                    MetadataColumn.DATE: pd.Timestamp("2026-01-01"),
                    MetadataColumn.READER_ID: "R1",
                    TIME: pd.Timedelta(hours=h),
                    DATA: value(w, h),
                    NAME: name,
                }
            )
    return pd.DataFrame(rows)


# --- select_window --------------------------------------------------------


def test_select_window_negative_start_is_relative_to_each_group_end():
    """The per-well window, on the only data that can show it: wells that
    stop at different times. On a normal plate every well shares a timepoint
    grid, so a per-well window and a run-wide one give the same rows -- which
    is why this needs a ragged frame to mean anything.
    """
    # C1 and C2 run 0-3h; C3 stops at 1h.
    df = pd.concat(
        [_kinetic(["C1", "C2"], hours=4), _kinetic(["C3"], hours=2)]
    )

    out = select_window(
        df, group_by=[WELL], window_start=pd.Timedelta(-1, "h")
    )

    # Each well keeps only its own last hour, inclusive.
    assert sorted(out[out[WELL] == "C1"][TIME].dt.total_seconds() / 3600) == [
        2.0,
        3.0,
    ]
    assert sorted(out[out[WELL] == "C3"][TIME].dt.total_seconds() / 3600) == [
        0.0,
        1.0,
    ]


def test_select_window_positive_bounds_are_absolute():
    df = _kinetic(["C1"], hours=5)

    out = select_window(
        df,
        group_by=[WELL],
        window_start=pd.Timedelta(1, "h"),
        window_end=pd.Timedelta(3, "h"),
    )

    assert sorted(out[TIME].dt.total_seconds() / 3600) == [1.0, 2.0, 3.0]


def test_select_window_negative_end_drops_the_tail():
    """Trimming a terminal instrument artifact: everything up to 1h before
    each well's own end."""
    df = _kinetic(["C1"], hours=6)

    out = select_window(df, group_by=[WELL], window_end=pd.Timedelta(-1, "h"))

    # Well ends at 5h, so the window closes at 4h, inclusive.
    assert sorted(out[TIME].dt.total_seconds() / 3600) == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
    ]


def test_select_window_unbounded_returns_everything():
    df = _kinetic(["C1"], hours=4)
    assert len(select_window(df, group_by=[WELL])) == len(df)


def test_select_window_without_time_column_is_a_no_op():
    df = _kinetic(["C1"], hours=2).drop(columns=[TIME])
    out = select_window(
        df, group_by=[WELL], window_start=pd.Timedelta(-1, "h")
    )
    assert len(out) == len(df)


# --- compute_reference_values -----------------------------------------------------


def test_a_well_with_missing_readings_still_counts_as_one_well():
    """Wells share a timepoint grid -- the reader scans the whole plate each
    cycle -- so unequal row counts mean dropped readings, not denser
    sampling. A well with gaps is still one well: its mean is less certain,
    but averaging rows instead would quietly spend the replicate."""
    full = _kinetic(
        ["A1", "A2"], hours=4, value=lambda w, h: {"A1": 1.0, "A2": 3.0}[w]
    )
    # A2 loses three of its four readings; its own mean is unchanged at 3.0.
    gappy = pd.concat(
        [full[full[WELL] == "A1"], full[full[WELL] == "A2"].head(1)],
        ignore_index=True,
    )

    ref_full = float(
        compute_reference_values(full, "Blank", window_start=None).iloc[0]
    )
    ref_gappy = float(
        compute_reference_values(gappy, "Blank", window_start=None).iloc[0]
    )

    assert ref_full == pytest.approx(2.0)  # (1 + 3) / 2
    # Unchanged by the gaps. Averaging rows would give (4*1 + 1*3)/5 = 1.4.
    assert ref_gappy == pytest.approx(2.0)


def test_reference_averages_wells_not_rows():
    """A well's own offset -- pipetting volume, position, optical path --
    does not average out over timepoints, only over wells. So the sample
    size is the well count, and each well enters exactly once."""
    df = pd.concat(
        [
            _kinetic(["A1", "A2"], hours=4, value=lambda w, h: 1.0),
            # A3 reported once; the rest of its readings were dropped.
            _kinetic(["A3"], hours=1, value=lambda w, h: 10.0),
        ]
    )

    ref = float(
        compute_reference_values(df, "Blank", window_start=None).iloc[0]
    )

    # Per-well means are 1, 1 and 10, so the reference is 4.
    assert ref == pytest.approx(4.0)
    # Averaging rows gives 18/9 = 2.0: A3's reading carries a ninth of the
    # weight of its well, so three replicates contribute as roughly 2.5.
    assert ref != pytest.approx(df[DATA].mean())


def test_short_reference_well_warns_but_still_contributes(caplog):
    # C3 stops early; it must still be in the reference, with a warning.
    df = pd.concat(
        [
            _kinetic(["C1", "C2"], hours=6, value=lambda w, h: 2.0),
            _kinetic(["C3"], hours=2, value=lambda w, h: 8.0),
        ]
    )

    with caplog.at_level("WARNING", logger="cdk.analysis.cytosol.reference"):
        ref = float(
            compute_reference_values(
                df, "Blank", window_start=pd.Timedelta(-1, "h")
            ).iloc[0]
        )

    assert any("stopped up to" in r.message for r in caplog.records)
    # (2 + 2 + 8) / 3 -- C3 contributes rather than being dropped.
    assert ref == pytest.approx(4.0)


def test_per_timepoint_gives_one_value_per_timepoint():
    df = _kinetic(["A1", "A2"], hours=4, value=lambda w, h: float(h))

    ref = compute_reference_values(df, "Blank", per_timepoint=True)

    assert len(ref) == 4
    assert list(ref.values) == [0.0, 1.0, 2.0, 3.0]


def test_per_timepoint_defaults_to_the_full_trace():
    """Inheriting the -1h default would silently NaN most of the run."""
    df = _kinetic(["A1"], hours=8, value=lambda w, h: float(h))

    assert len(compute_reference_values(df, "Blank", per_timepoint=True)) == 8


def test_per_timepoint_on_endpoint_data_is_a_no_op():
    df = _kinetic(["A1", "A2"], hours=1, value=lambda w, h: 5.0).drop(
        columns=[TIME]
    )

    collapsed = compute_reference_values(df, "Blank", window_start=None)
    per_point = compute_reference_values(df, "Blank", per_timepoint=True)

    assert float(collapsed.iloc[0]) == float(per_point.iloc[0]) == 5.0


def test_spectrum_reference_is_per_wavelength():
    emission = PlateReaderDataColumn.EMISSION
    df = pd.DataFrame(
        {
            WELL: ["A1", "A1", "A2", "A2"],
            READ: ["Scan"] * 4,
            emission: [500, 510, 500, 510],
            DATA: [1.0, 2.0, 3.0, 4.0],
            NAME: ["Blank"] * 4,
        }
    )

    ref = compute_reference_values(df, "Blank", window_start=None)

    # One value per wavelength, averaged over the two wells.
    assert len(ref) == 2
    assert sorted(ref.values) == [2.0, 3.0]


def test_unknown_reference_name_raises_and_lists_what_is_there():
    df = _kinetic(["A1"], name="Blank")

    with pytest.raises(ValueError, match="No rows named 'Standard'"):
        compute_reference_values(df, "Standard")


def test_missing_name_column_raises():
    df = _kinetic(["A1"]).drop(columns=[NAME])

    with pytest.raises(KeyError, match="No 'Name' column"):
        compute_reference_values(df, "Blank")


# --- combine_with_reference -----------------------------------------------


def test_combine_preserves_row_count_and_warns_on_unmatched(caplog):
    # Two reads; only GFP has a blank. The RFP rows must survive as NaN.
    blanks = _kinetic(["A1"], hours=2, value=lambda w, h: 1.0)
    samples = _kinetic(["B1"], hours=2, value=lambda w, h: 5.0, name="S1")
    rfp = samples.copy()
    rfp[READ] = "RFP"
    df = pd.concat([blanks, samples, rfp], ignore_index=True)

    ref = compute_reference_values(df, "Blank", window_start=None)
    with caplog.at_level("WARNING", logger="cdk.analysis.cytosol.reference"):
        out = combine_with_reference(
            df, ref, source_col=DATA, combine=lambda a, b: a - b
        )

    assert len(out) == len(df)  # left join: nothing dropped
    assert out[df[READ] == "RFP"].isna().all()
    assert any("no matching reference" in r.message for r in caplog.records)


def test_combine_broadcasts_a_scalar_reference():
    df = _kinetic(["A1", "A2"], hours=2, value=lambda w, h: 3.0)

    ref = compute_reference_values(df, "Blank", group_by=[], window_start=None)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=lambda a, b: a - b
    )

    assert len(out) == len(df)
    assert (out == 0.0).all()


def test_per_timepoint_recovers_a_flat_signal_from_a_drifting_blank():
    """The point of per_timepoint: a blank drifting 0.1 -> 0.4 under a
    sample whose true signal is a flat 1.0. Collapsed to one scalar it
    leaves a spurious trend; matched per timepoint it does not."""
    drift = [0.1, 0.2, 0.3, 0.4]
    blank = _kinetic(["A1"], hours=4, value=lambda w, h: drift[h])
    sample = _kinetic(
        ["B1"], hours=4, value=lambda w, h: drift[h] + 1.0, name="S1"
    )
    df = pd.concat([blank, sample], ignore_index=True)

    ref = compute_reference_values(df, "Blank", per_timepoint=True)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=lambda a, b: a - b
    )

    recovered = out[df[NAME] == "S1"]
    assert np.allclose(recovered.values, 1.0)


def test_collapsed_blank_leaves_the_drift_behind():
    """The documented consequence of the default: same data, collapsed
    reference, and the 0.3 drift survives into the blanked signal."""
    drift = [0.1, 0.2, 0.3, 0.4]
    blank = _kinetic(["A1"], hours=4, value=lambda w, h: drift[h])
    sample = _kinetic(
        ["B1"], hours=4, value=lambda w, h: drift[h] + 1.0, name="S1"
    )
    df = pd.concat([blank, sample], ignore_index=True)

    ref = compute_reference_values(df, "Blank", window_start=None)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=lambda a, b: a - b
    )

    recovered = out[df[NAME] == "S1"].values
    assert not np.allclose(recovered, 1.0)
    assert recovered[-1] - recovered[0] == pytest.approx(0.3)


def test_per_timepoint_with_bounds_nans_out_of_window_rows(caplog):
    df = pd.concat(
        [
            _kinetic(["A1"], hours=6, value=lambda w, h: 1.0),
            _kinetic(["B1"], hours=6, value=lambda w, h: 5.0, name="S1"),
        ],
        ignore_index=True,
    )

    ref = compute_reference_values(
        df, "Blank", per_timepoint=True, window_start=pd.Timedelta(3, "h")
    )
    with caplog.at_level("WARNING", logger="cdk.analysis.cytosol.reference"):
        out = combine_with_reference(
            df, ref, source_col=DATA, combine=lambda a, b: a - b
        )

    in_window = df[TIME] >= pd.Timedelta(3, "h")
    assert out[in_window].notna().all()
    assert out[~in_window].isna().all()
    assert len(out) == len(df)


# --- Ported from test_transforms.py's apply_reference tests ---------------

# These pin the scalar behavior apply_reference defined, on frames with no
# Well column at all -- which is the shape a loader produces before a
# platemap is merged. They are what shows whether the move to
# mean-of-well-means disturbed anything it should not have.


def _endpoint_df():
    """Two reads; one Blank row and two S1 rows per read."""
    rows = []
    for read, blank_val in [("GFP", 100.0), ("RFP", 150.0)]:
        rows.append({NAME: "Blank", READ: read, DATA: blank_val})
        rows.append({NAME: "S1", READ: read, DATA: blank_val + 10})
        rows.append({NAME: "S1", READ: read, DATA: blank_val + 20})
    return pd.DataFrame(rows)


def test_endpoint_subtract_is_per_read():
    df = _endpoint_df()

    ref = compute_reference_values(df, "Blank", name_col=NAME)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=operator.sub
    )

    assert isinstance(out, pd.Series)
    assert out.index.equals(df.index)
    assert out[df[NAME] == "Blank"].tolist() == [0.0, 0.0]
    assert sorted(out[df[NAME] == "S1"].tolist()) == [10.0, 10.0, 20.0, 20.0]


def test_endpoint_divide_is_per_read():
    df = _endpoint_df()

    ref = compute_reference_values(df, "Blank", name_col=NAME)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=operator.truediv
    )

    gfp_s1 = out[(df[NAME] == "S1") & (df[READ] == "GFP")].tolist()
    assert gfp_s1 == pytest.approx([1.1, 1.2])


def test_missing_reference_name_raises():
    df = _endpoint_df()

    with pytest.raises(ValueError, match="Nope"):
        compute_reference_values(df, "Nope", name_col=NAME)


def test_kinetic_reference_uses_the_trailing_window():
    # The blank rises mid-run; only the trailing hour should be averaged.
    times = pd.to_timedelta([0, 1, 2, 3], unit="h")
    rows = [
        {NAME: "Blank", READ: "GFP", TIME: t, DATA: v}
        for t, v in zip(times, [0.0, 0.0, 100.0, 100.0])
    ]
    rows += [{NAME: "S1", READ: "GFP", TIME: t, DATA: 250.0} for t in times]
    df = pd.DataFrame(rows)

    ref = compute_reference_values(df, "Blank", name_col=NAME)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=operator.sub
    )

    # Trailing hour is t in {2, 3}, so the blank is 100, broadcast over time.
    assert (out[df[NAME] == "S1"] == 150.0).all()


def test_reference_is_never_pooled_across_plates():
    # Two plates with their own blank levels; the reference must be computed
    # per plate, never averaged across them.
    rows = []
    for start, blank_val in [("p1", 100.0), ("p2", 500.0)]:
        for name, value in [("Blank", blank_val), ("S1", blank_val + 10)]:
            rows.append(
                {
                    NAME: name,
                    READ: "GFP",
                    MetadataColumn.DATE: start,
                    MetadataColumn.READER_ID: "R1",
                    DATA: value,
                }
            )
    df = pd.DataFrame(rows)

    ref = compute_reference_values(df, "Blank", name_col=NAME)
    out = combine_with_reference(
        df, ref, source_col=DATA, combine=operator.sub
    )

    # Each S1 sees its own plate's blank, so both come out at 10 -- pooling
    # would give 300 and yield -190 and +210.
    assert out[df[NAME] == "S1"].tolist() == [10.0, 10.0]


# --- The "auto" window default --------------------------------------------


def test_auto_window_is_the_trailing_hour_when_collapsing():
    df = _kinetic(["A1"], hours=6, value=lambda w, h: float(h))

    auto = float(compute_reference_values(df, "Blank").iloc[0])
    explicit = float(
        compute_reference_values(
            df, "Blank", window_start=pd.Timedelta(-1, "h")
        ).iloc[0]
    )

    assert auto == pytest.approx(explicit)
    assert auto == pytest.approx(4.5)  # mean of h=4,5


def test_auto_window_is_the_full_trace_per_timepoint():
    """Inheriting a trailing window here would leave most of the run
    without a reference."""
    df = _kinetic(["A1"], hours=6, value=lambda w, h: float(h))

    assert len(compute_reference_values(df, "Blank", per_timepoint=True)) == 6


def test_none_window_still_means_unbounded():
    """'auto' takes the "not given" role so None keeps its usual meaning."""
    df = _kinetic(["A1"], hours=6, value=lambda w, h: float(h))

    ref = float(
        compute_reference_values(df, "Blank", window_start=None).iloc[0]
    )

    assert ref == pytest.approx(2.5)  # mean of h=0..5, the whole trace


# --- The six-column default -----------------------------------------------


def _with_id_columns(df):
    """_kinetic() carries Well, Read and Name; add the session and platemap
    identity so the frame has all six of ID_COLUMNS."""
    out = df.copy()
    out[MetadataColumn.DATE] = "2026-01-01 09:00"
    out[MetadataColumn.READER_ID] = "R1"
    out[PlatemapColumn.DATE] = "2026-01-01"
    out[PlatemapColumn.EXPERIMENT] = "E1"
    return out


def test_default_group_by_is_the_six_id_columns():
    """The value alone cannot show this: on a single-plate frame, grouping by
    all six, by Well alone, or not at all give the same number. The index is
    what distinguishes them, so the index is what this pins."""
    df = _with_id_columns(_kinetic(["A1", "A2"], name="Fluorescein"))

    ref = compute_reference_values(df, "Fluorescein", name_col=NAME)

    # Well is the one column dropped: it is averaged over, not matched on.
    assert list(ref.index.names) == [
        "Start Time",
        "Reader ID",
        "Date",
        "Experiment",
        "Read",
    ]


def test_group_by_none_means_no_grouping():
    """None is "no grouping", agreeing with select_window. The six-column
    unit is the signature's literal default now, so None no longer has to
    stand in for it."""
    df = _with_id_columns(_kinetic(["A1", "A2"], name="Fluorescein"))

    pooled = compute_reference_values(
        df, "Fluorescein", group_by=None, name_col=NAME
    )

    assert list(pooled.index.names) == [None]
    assert len(pooled) == 1


def test_unknown_window_string_names_the_valid_options():
    df = _kinetic(["A1"], hours=3)

    with pytest.raises(ValueError, match="Timedelta, None, or 'auto'"):
        compute_reference_values(df, "Blank", window_start="last hour")


# --- compute_window_means: the stage compute_reference_values builds on ---


def test_window_means_keep_the_wells_apart():
    """compute_reference_values then averages these; a standard curve wants
    them as they are, one point per well."""
    data = _kinetic(
        ["A1", "A2", "A3"],
        value=lambda w, h: {"A1": 1.0, "A2": 2.0, "A3": 3.0}[w],
    )

    per_well = compute_window_means(data, window_start=None)
    collapsed = compute_reference_values(data, "Blank", window_start=None)

    assert sorted(per_well.to_numpy()) == [1.0, 2.0, 3.0]
    assert WELL in (per_well.index.names or [])
    np.testing.assert_allclose(collapsed.to_numpy(), [2.0])


def test_window_means_honor_the_window():
    """Same bound convention as everything else here: negative is relative
    to each well's own last timepoint."""
    data = _kinetic(["A1"], hours=4, value=lambda w, h: float(h))

    last_two = compute_window_means(data, window_start=pd.Timedelta(hours=-1))

    # Hours 0..3; the trailing hour of a 3-hour run is hours 2 and 3.
    np.testing.assert_allclose(last_two.to_numpy(), [2.5])


def test_window_means_average_every_row_they_are_handed():
    """Choosing the rows is the caller's job: a standard curve hands over
    wells that each carry their own Name, and all of them are kept."""
    data = pd.concat(
        [
            _kinetic(["A1"], value=lambda w, h: 1.0, name="Std 1 uM"),
            _kinetic(["A2"], value=lambda w, h: 2.0, name="Std 2 uM"),
        ]
    )

    per_well = compute_window_means(data, window_start=None)

    assert sorted(per_well.to_numpy()) == [1.0, 2.0]


def test_empty_window_error_names_the_fix():
    data = _kinetic(["A1"], hours=2)

    with pytest.raises(ValueError, match="left no rows; widen it"):
        compute_window_means(
            data,
            window_start=pd.Timedelta(hours=5),
            window_end=pd.Timedelta(hours=6),
        )
