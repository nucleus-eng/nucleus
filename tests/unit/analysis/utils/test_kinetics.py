"""Kinetic parameter derivations.

The lag test is the load-bearing one: `t0 - 2/k` looks like it should be the
tangent's crossing of y=0 and is not, so it invites a "correction" that would
silently change every reported lag.
"""

import numpy as np
import pandas as pd
import pytest

from cdk.analysis.utils.fitting import FIT_FUNCTIONS
from cdk.analysis.utils.kinetics import kinetic_analysis
from cdk.instruments.platereader.constants import (
    KineticOutput as K,
    PlateReaderDataColumn as C,
)

# A planted sigmoid_drift_offset with both a drift and an offset, so the two
# terms that cancel from the lag are each non-zero.
L, k, t0, b, tau, c = 10.0, 1.5, 6.0, 0.30, 0.0, 4.0


def _frame():
    f = FIT_FUNCTIONS["sigmoid_drift_offset"]
    hours = np.arange(0, 12.25, 0.25)
    return pd.DataFrame(
        [
            {
                C.WELL: "A1",
                C.READ: "GFP",
                "Name": "S1",
                "Type": "Sample",
                C.TIME: pd.to_timedelta(h, unit="h"),
                C.DATA: float(f(h, L, k, t0, b, tau, c)),
            }
            for h in hours
        ]
    )


def _fit_row():
    out = kinetic_analysis(
        _frame(),
        data_column=C.DATA,
        group_by=["Name", C.READ, C.WELL],
        fit_function_name="sigmoid_drift_offset",
    )
    return out.reset_index().iloc[0]


def test_lag_is_the_tangent_baseline_intercept():
    """Lag is where the max-velocity tangent meets the curve's own baseline
    `c + b(t - tau)` -- NOT where it crosses y = 0. The drift and the offset
    cancel from that intersection, which is why one formula serves all three
    fit functions.
    """
    row = _fit_row()
    p = row[K.FIT_PARAMS]
    L_, k_, t0_, b_ = p[0], p[1], p[2], p[3]
    maxV = k_ * L_ / 4
    f = FIT_FUNCTIONS["sigmoid_drift_offset"]

    slope = maxV + b_  # the tangent as drawn, drift included
    y_t0 = float(f(t0_, *p))
    baseline_intercept = (y_t0 - slope * t0_ - p[5] + b_ * p[4]) / (b_ - slope)
    zero_crossing = (0.0 - y_t0) / slope + t0_

    lag_h = row[K.LAG_TIME].total_seconds() / 3600.0

    assert lag_h == pytest.approx(baseline_intercept, rel=1e-6)
    # The "obvious correction" a reader might make. It must NOT match, or the
    # test would pass after someone rewrites the formula to intercept y=0.
    assert abs(lag_h - zero_crossing) > 0.5


def test_lag_is_invariant_to_drift_and_offset():
    """Same sigmoid, no drift and no offset: the reported lag is unchanged."""
    f = FIT_FUNCTIONS["sigmoid_drift_offset"]
    hours = np.arange(0, 12.25, 0.25)
    plain = pd.DataFrame(
        [
            {
                C.WELL: "A1",
                C.READ: "GFP",
                "Name": "S1",
                "Type": "Sample",
                C.TIME: pd.to_timedelta(h, unit="h"),
                C.DATA: float(f(h, L, k, t0, 0.0, 0.0, 0.0)),
            }
            for h in hours
        ]
    )
    out = kinetic_analysis(
        plain,
        data_column=C.DATA,
        group_by=["Name", C.READ, C.WELL],
        fit_function_name="sigmoid_drift_offset",
    )

    with_terms = _fit_row()[K.LAG_TIME].total_seconds() / 3600.0
    without = out.reset_index().iloc[0][K.LAG_TIME].total_seconds() / 3600.0

    assert with_terms == pytest.approx(without, abs=1e-3)
    assert with_terms == pytest.approx(t0 - 2.0 / k, abs=1e-3)
