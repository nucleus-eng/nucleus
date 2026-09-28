"""Tests for the read-ratio transform."""

import pandas as pd
import pytest

from cdk.instruments.platereader.constants import PlateReaderDataColumn
from cdk.analysis.cytosol.ratio import compute_read_ratio

DATA = PlateReaderDataColumn.DATA
READ = PlateReaderDataColumn.READ
TIME = PlateReaderDataColumn.TIME

WELL = PlateReaderDataColumn.WELL
EXCITATION = PlateReaderDataColumn.EXCITATION
EMISSION = PlateReaderDataColumn.EMISSION
DATA_RATIO = PlateReaderDataColumn.DATA_RATIO


def _endpoint_two_read_df():
    # Well A1: 490 read = 3000, 440 read = 1000  -> ratio 3.0
    # Well A2: 490 read = 2000, 440 read = 1000  -> ratio 2.0
    rows = [
        {
            WELL: "A1",
            READ: "490,535",
            EXCITATION: 490,
            EMISSION: 535,
            DATA: 3000.0,
        },
        {
            WELL: "A1",
            READ: "440,535",
            EXCITATION: 440,
            EMISSION: 535,
            DATA: 1000.0,
        },
        {
            WELL: "A2",
            READ: "490,535",
            EXCITATION: 490,
            EMISSION: 535,
            DATA: 2000.0,
        },
        {
            WELL: "A2",
            READ: "440,535",
            EXCITATION: 440,
            EMISSION: 535,
            DATA: 1000.0,
        },
    ]
    return pd.DataFrame(rows)


def _kinetic_two_read_df():
    # Two reads with OFFSET timestamps; 440 is constant 1000.
    rows = []
    for i, base in enumerate([0, 5, 10]):  # minutes
        # 490 read at base + 0s; 440 read at base + 20s (offset)
        rows.append(
            {
                WELL: "A1",
                READ: "490,535",
                EXCITATION: 490,
                EMISSION: 535,
                TIME: pd.to_timedelta(f"0:{base:02d}:00"),
                DATA: 1000.0 * (i + 1),
            }
        )
        rows.append(
            {
                WELL: "A1",
                READ: "440,535",
                EXCITATION: 440,
                EMISSION: 535,
                TIME: pd.to_timedelta(f"0:{base:02d}:20"),
                DATA: 1000.0,
            }
        )
    return pd.DataFrame(rows)


def test_compute_read_ratio_endpoint():
    df = _endpoint_two_read_df()
    out = compute_read_ratio(
        df,
        numerator_read="490,535",
        denominator_read="440,535",
        name="490,535 / 440,535",
    )
    assert len(out) == 2  # one row per well
    a1 = out[out[WELL] == "A1"].iloc[0]
    assert a1[DATA_RATIO] == 3.0
    assert a1[READ] == "490,535 / 440,535"
    # Differing identity column nulled or composite; shared kept.
    assert a1[EMISSION] == 535
    assert pd.isna(a1[EXCITATION]) or a1[EXCITATION] == "490 / 440"


def test_compute_read_ratio_kinetic_positional_no_nans():
    df = _kinetic_two_read_df()
    out = compute_read_ratio(
        df,
        numerator_read="490,535",
        denominator_read="440,535",
        name="490,535 / 440,535",
    )
    assert len(out) == 3  # paired by position, full length
    assert out[DATA_RATIO].notna().all()
    assert sorted(out[DATA_RATIO].tolist()) == [1.0, 2.0, 3.0]
    # Result carries the NUMERATOR's timestamps (00s, not 20s).
    assert out[TIME].dt.seconds.mod(60).eq(0).all()


def test_compute_read_ratio_missing_read_raises():
    df = _endpoint_two_read_df()
    with pytest.raises(ValueError, match="not present"):
        compute_read_ratio(
            df,
            numerator_read="999,999",
            denominator_read="440,535",
            name="x",
        )


def test_a_downgraded_spectrum_still_pairs_at_matching_wavelength():
    """The behaviour change in B4: the columns decide, not the label.

    Two paths produce a frame whose format says endpoint while its columns
    still sweep a wavelength -- a spectrum with multiple read modalities, and
    an endpoint|spectrum merge -- and both warn when they do it. Honouring
    the label would pair row i with row i as stored, which is arbitrary and,
    since the sort is unstable, not even reproducible. Pairing at matching
    wavelength is meaningful, so the ratio asks the data.

    The frame below is stored with the denominator's wavelengths REVERSED,
    so the two rules give visibly different answers.
    """
    num = pd.DataFrame(
        {
            WELL: ["A1"] * 3,
            READ: ["num"] * 3,
            EMISSION: [500, 510, 520],
            DATA: [100.0, 200.0, 300.0],
        }
    )
    den = pd.DataFrame(
        {
            WELL: ["A1"] * 3,
            READ: ["den"] * 3,
            EMISSION: [520, 510, 500],
            DATA: [3.0, 2.0, 1.0],
        }
    )
    df = pd.concat([num, den], ignore_index=True)

    out = compute_read_ratio(
        df, numerator_read="num", denominator_read="den", name="num/den"
    )

    # Sorted by wavelength on both sides: 500/1, 510/2, 520/3 -> all 100.
    by_wavelength = out.sort_values(EMISSION)[DATA_RATIO].tolist()
    assert by_wavelength == [100.0, 100.0, 100.0]


def test_two_excitation_scans_pair_along_excitation():
    """The pairing axis comes from one read's rows, not the whole frame.

    Each read here is an excitation scan at its own fixed emission. Across
    the WHOLE frame both wavelength columns vary -- Emission because the two
    reads differ in it, Excitation because each sweeps it -- and Emission is
    first among the candidates, so deriving the axis from the frame picks a
    column that is CONSTANT within each read. Sorting by it is a no-op, and
    pairing silently falls back to stored order.

    The denominator's rows are stored in reverse, so the two derivations give
    different answers.
    """
    num = pd.DataFrame(
        {
            WELL: ["A1"] * 3,
            READ: ["num"] * 3,
            EMISSION: [600, 600, 600],
            EXCITATION: [400, 450, 500],
            DATA: [100.0, 200.0, 300.0],
        }
    )
    den = pd.DataFrame(
        {
            WELL: ["A1"] * 3,
            READ: ["den"] * 3,
            EMISSION: [650, 650, 650],
            EXCITATION: [500, 450, 400],
            DATA: [3.0, 2.0, 1.0],
        }
    )
    df = pd.concat([num, den], ignore_index=True)

    out = compute_read_ratio(
        df, numerator_read="num", denominator_read="den", name="num/den"
    )

    # Paired at matching excitation: 400/1, 450/2, 500/3 -> all 100.
    by_excitation = out.sort_values(EXCITATION)[DATA_RATIO].tolist()
    assert by_excitation == [100.0, 100.0, 100.0]


def test_endpoint_pairing_follows_stored_order_deterministically():
    """With no ordering axis, pairing falls back to stored order -- so that
    order has to be preserved by the sort.

    pandas applies `kind` only when sorting on a single column, routing
    multi-column sorts through the already-stable lexsort. A frame carrying
    the full set of ID columns therefore has several group keys and is stable
    by accident; this one carries only Well, which is the case that is not.
    Quicksort permutes ties at this size, and it permutes the two reads
    differently, so the pairing scrambles.
    """
    n = 40
    num = pd.DataFrame(
        {
            WELL: ["A1"] * n,
            READ: ["num"] * n,
            DATA: [float(i + 1) for i in range(n)],
        }
    )
    den = pd.DataFrame(
        {
            WELL: ["A1"] * n,
            READ: ["den"] * n,
            DATA: [float(n - i) for i in range(n)],
        }
    )
    df = pd.concat([num, den], ignore_index=True)

    out = compute_read_ratio(
        df, numerator_read="num", denominator_read="den", name="num/den"
    )

    # Row i of each read pairs with row i as stored: (i+1) / (n-i).
    assert out[DATA_RATIO].tolist() == [(i + 1) / (n - i) for i in range(n)]
