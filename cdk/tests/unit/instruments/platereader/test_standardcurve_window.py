"""The time window on StandardCurve.fit, and the per-well collapse it feeds.

The fixture plants a response that CHANGES over the run -- ramping in for
two hours, then flat -- so a fit over the trailing hour and a fit over the
whole run must disagree. Without that, every window would look correct.
"""

import numpy as np
import pandas as pd
import pytest

from cdk.instruments.platereader import PlateReaderData, PlateReaderDataFormat
from cdk.instruments.platereader.constants import PlateReaderDataColumn

WELL = PlateReaderDataColumn.WELL
READ = PlateReaderDataColumn.READ
TIME = PlateReaderDataColumn.TIME
DATA = PlateReaderDataColumn.DATA
NAME = "Name"

CONCS = [0.0, 1.0, 2.0, 3.0, 4.0]
# Zero-mean within each concentration, so the planted line is recoverable
# exactly while the wells still differ from one another.
WELL_OFFSETS = [-0.05, 0.0, 0.05]
SLOPE_LATE = 2.0
INTERCEPT = 1.0
RUN_HOURS = 3.0
STEP_HOURS = 1 / 6
RAMP_HOURS = 2.0


def _slope_at(t_hours: float) -> float:
    """Response ramps in over RAMP_HOURS, then holds at SLOPE_LATE."""
    return SLOPE_LATE * min(t_hours / RAMP_HOURS, 1.0)


def _times():
    n = int(round(RUN_HOURS / STEP_HOURS)) + 1
    return [i * STEP_HOURS for i in range(n)]


def _kinetic_standards_block(truncate=None):
    """Standards at CONCS x 3 replicate wells x 19 timepoints.

    truncate: (well, keep_n) -- keep only the first keep_n timepoints of
    that well, so row counts differ between wells.
    """
    rows = []
    for c_i, conc in enumerate(CONCS):
        for r_i, offset in enumerate(WELL_OFFSETS):
            well = f"{chr(ord('A') + r_i)}{c_i + 1}"
            keep = truncate[1] if truncate and truncate[0] == well else None
            for t_i, t in enumerate(_times()):
                if keep is not None and t_i >= keep:
                    break
                rows.append(
                    {
                        WELL: well,
                        READ: "od:600",
                        NAME: "Standard",
                        "conc": conc,
                        TIME: pd.Timedelta(hours=t),
                        DATA: _slope_at(t) * conc + INTERCEPT + offset,
                    }
                )
    return PlateReaderData(
        data=pd.DataFrame(rows),
        platemap_columns={NAME, "conc"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.KINETIC,
    )


def test_kinetic_fit_gives_one_point_per_well():
    """Not one per timepoint: 15 wells, 19 timepoints each, 15 points."""
    curve = _kinetic_standards_block().fit_standard_curve(known="conc")

    assert len(curve.points) == len(CONCS) * len(WELL_OFFSETS)
    assert curve.points[WELL].nunique() == len(curve.points)


def test_default_window_reads_the_trailing_hour():
    """The plateau, where the planted line is (SLOPE_LATE, INTERCEPT)."""
    curve = _kinetic_standards_block().fit_standard_curve(known="conc")

    np.testing.assert_allclose(
        curve.result.params, [SLOPE_LATE, INTERCEPT], atol=1e-9
    )


def test_whole_run_window_averages_the_ramp_in():
    """window_start=None is the escape hatch, and it reads differently --
    the mean slope over a run that spends two hours ramping."""
    block = _kinetic_standards_block()
    expected = np.mean([_slope_at(t) for t in _times()])

    curve = block.fit_standard_curve(known="conc", window_start=None)

    np.testing.assert_allclose(curve.result.params[0], expected, atol=1e-9)
    assert curve.result.params[0] < SLOPE_LATE


def test_explicit_window_bounds_select_the_ramp():
    """Absolute bounds, t=0 to t=1h: mean slope over the first hour."""
    block = _kinetic_standards_block()
    window = [t for t in _times() if t <= 1.0]
    expected = np.mean([_slope_at(t) for t in window])

    curve = block.fit_standard_curve(
        known="conc",
        window_start=pd.Timedelta(0),
        window_end=pd.Timedelta(hours=1),
    )

    np.testing.assert_allclose(curve.result.params[0], expected, atol=1e-9)


def test_window_that_selects_nothing_says_how_to_widen_it():
    with pytest.raises(ValueError, match="widen it"):
        _kinetic_standards_block().fit_standard_curve(
            known="conc", window_start=pd.Timedelta(hours=100)
        )


def test_curve_records_the_resolved_window():
    """'auto' is not a provenance record; the bounds it resolved to are."""
    curve = _kinetic_standards_block().fit_standard_curve(known="conc")

    assert curve.window == {
        "window_start": pd.Timedelta(-1, "h"),
        "window_end": None,
    }


def _rows(block):
    df = block.data
    return df[df[NAME] == "Standard"]


def test_per_well_collapse_equals_the_row_weighted_fit():
    """The claim the design rests on: collapsing per well and fitting every
    row with weight 1/n_i are the same estimator, because f(x) is constant
    within a well. Checked where it is not vacuous -- one well ends early,
    so the row counts differ.
    """
    block = _kinetic_standards_block(truncate=("B3", 5))
    rows = _rows(block)

    curve = block.fit_standard_curve(known="conc", window_start=None)

    # np.polyfit weights the residuals, so SSE weights of 1/n are w = 1/sqrt(n).
    counts = rows.groupby(WELL)[DATA].transform("size").to_numpy(dtype=float)
    weighted = np.polyfit(
        rows["conc"].to_numpy(dtype=float),
        rows[DATA].to_numpy(dtype=float),
        1,
        w=1.0 / np.sqrt(counts),
    )

    np.testing.assert_allclose(curve.result.params, weighted, atol=1e-9)


def test_unweighted_rows_would_have_given_a_different_answer():
    """The other half of the claim: 'just fit every row' is NOT the same
    estimator once wells contribute different numbers of rows."""
    block = _kinetic_standards_block(truncate=("B3", 5))
    rows = _rows(block)

    curve = block.fit_standard_curve(known="conc", window_start=None)
    unweighted = np.polyfit(
        rows["conc"].to_numpy(dtype=float),
        rows[DATA].to_numpy(dtype=float),
        1,
    )

    assert not np.allclose(curve.result.params, unweighted, atol=1e-6)


def test_endpoint_blocks_are_untouched_by_the_window():
    """No Time axis: the window is a no-op and the collapse is the identity,
    so an endpoint fit reads exactly as it did before windows existed."""
    df = pd.DataFrame(
        [
            {WELL: w, READ: "od:600", NAME: "Standard", "conc": c, DATA: 2 * c}
            for w, c in [("A1", 0.0), ("A2", 1.0), ("A3", 2.0)]
        ]
    )
    block = PlateReaderData(
        data=df,
        platemap_columns={NAME, "conc"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
    )

    bare = block.fit_standard_curve(known="conc")
    unbounded = block.fit_standard_curve(known="conc", window_start=None)

    assert len(bare.points) == 3
    np.testing.assert_allclose(bare.result.params, [2.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(
        bare.result.params, unbounded.result.params, atol=1e-12
    )


def test_plot_draws_one_marker_per_well_not_per_timepoint():
    """The plot reads curve.points, so the markers, the error bars and the
    line all describe the same numbers the fit saw."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.collections
    import matplotlib.pyplot as plt

    curve = _kinetic_standards_block().fit_standard_curve(known="conc")
    g = curve.plot()

    scatters = [
        c
        for c in g.axes.flat[0].collections
        if isinstance(c, matplotlib.collections.PathCollection)
    ]
    assert sum(len(c.get_offsets()) for c in scatters) == len(curve.points)
    plt.close("all")


def test_error_bars_show_the_spread_between_wells():
    """Three wells per concentration, so the SD at each x is theirs -- not
    the within-well read noise the old all-timepoints scatter mixed in."""
    block = _kinetic_standards_block()
    curve = block.fit_standard_curve(known="conc")

    spread = curve.points.groupby("conc")[DATA].std()

    assert len(spread) == len(CONCS)
    np.testing.assert_allclose(
        spread.to_numpy(), np.std(WELL_OFFSETS, ddof=1), atol=1e-9
    )


def test_spectrum_standards_stay_per_wavelength():
    """The collapse never averages across a spectrum: the wavelength joins
    the group key, so a spectrum block gives one point per well PER
    wavelength rather than one smeared point per well. (Fitting a curve on
    a spectrum is still the wrong move -- select a wavelength first -- but
    it should not silently average the spectrum away.)"""
    emission = PlateReaderDataColumn.EMISSION
    rows = [
        {
            WELL: well,
            READ: "fluor:490",
            NAME: "Standard",
            "conc": conc,
            emission: wl,
            DATA: 2.0 * conc + wl / 100.0,
        }
        for well, conc in [("A1", 0.0), ("A2", 1.0), ("A3", 2.0)]
        for wl in (510.0, 520.0)
    ]
    block = PlateReaderData(
        data=pd.DataFrame(rows),
        platemap_columns={NAME, "conc"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.SPECTRUM,
    )

    curve = block.fit_standard_curve(known="conc")

    assert len(curve.points) == 6
    assert curve.points[emission].nunique() == 2
