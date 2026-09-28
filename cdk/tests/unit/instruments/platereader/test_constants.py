# tests/unit/instruments/platereader/test_constants.py
"""Tests for the introspection in constants.py: spectrum_columns, x_column
and infer_format.

These three ask the same question of a frame's columns -- what does this
frame vary along -- and each is the other's test order, so they are worth
pinning together. Until now they were exercised only indirectly, through
PlateReaderData.create in test_result.py.
"""
import pandas as pd

from cdk.instruments.platereader.constants import (
    PlateReaderDataColumn,
    PlateReaderDataFormat,
    infer_format,
    spectrum_columns,
    x_column,
)

EMISSION = PlateReaderDataColumn.EMISSION
EXCITATION = PlateReaderDataColumn.EXCITATION
TIME = PlateReaderDataColumn.TIME


def _spectrum(n=3):
    """A swept emission axis at a fixed excitation."""
    return pd.DataFrame(
        {
            EMISSION: [500 + 10 * i for i in range(n)],
            EXCITATION: [485] * n,
            PlateReaderDataColumn.DATA: [1.0] * n,
        }
    )


def _kinetic(n=3):
    return pd.DataFrame(
        {
            TIME: pd.to_timedelta([f"{i}h" for i in range(n)]),
            PlateReaderDataColumn.DATA: [1.0] * n,
        }
    )


def _endpoint():
    return pd.DataFrame({PlateReaderDataColumn.DATA: [1.0, 2.0]})


# --- spectrum_columns -----------------------------------------------------


def test_spectrum_columns_returns_only_the_varying_axis():
    """Excitation is present but constant, so it is not what makes this a
    spectrum -- the filter is load-bearing for infer_format."""
    assert spectrum_columns(_spectrum()) == [EMISSION]


def test_spectrum_columns_is_empty_for_a_single_wavelength_read():
    df = _spectrum(n=1)

    assert spectrum_columns(df) == []


def test_spectrum_columns_returns_every_varying_axis():
    """compute_reference_values needs all of them: each joins the match key,
    so a spectrum reference stays per-wavelength."""
    df = pd.DataFrame(
        {EMISSION: [500, 510, 500, 510], EXCITATION: [400, 400, 450, 450]}
    )

    assert spectrum_columns(df) == [EMISSION, EXCITATION]


# --- x_column -------------------------------------------------------------


def test_x_column_is_the_wavelength_for_a_spectrum():
    assert x_column(_spectrum()) == EMISSION


def test_x_column_is_time_for_a_kinetic_frame():
    assert x_column(_kinetic()) == TIME


def test_x_column_prefers_wavelength_when_a_frame_carries_both():
    """A timestamped spectrum scan varies along wavelength; Time is when the
    acquisition happened, not what the measurement varies along."""
    df = _spectrum()
    df[TIME] = pd.to_timedelta(["0h", "0h", "0h"])

    assert x_column(df) == EMISSION


def test_x_column_is_none_for_an_endpoint():
    assert x_column(_endpoint()) is None


# --- infer_format ---------------------------------------------------------


def test_infer_format_reads_as_x_columns_own_test_order():
    assert infer_format(_spectrum()) == PlateReaderDataFormat.SPECTRUM
    assert infer_format(_kinetic()) == PlateReaderDataFormat.KINETIC
    assert infer_format(_endpoint()) == PlateReaderDataFormat.ENDPOINT


def test_infer_format_spectrum_test_is_variation_not_presence():
    """A constant Emission column is a single-wavelength read, not a
    spectrum. Note the asymmetry with the Time test below, which is presence
    only -- a one-timepoint frame still infers KINETIC."""
    assert infer_format(_spectrum(n=1)) == PlateReaderDataFormat.ENDPOINT
    assert infer_format(_kinetic(n=1)) == PlateReaderDataFormat.KINETIC
