# tests/unit/instruments/platereader/test_data.py
"""Tests for the PlateReaderData block's plain data-container surface:

  * block merge (``PlateReaderData.__or__``),
  * boolean-mask and slice row selection (``__getitem__``),
  * keyword row selection (``select``),
  * time-window row selection (``select_time``),
  * format inference on ``create``,
  * explicit non-iterability.

The container that holds these blocks is covered in ``test_result.py``;
transform-pipeline behavior (blank/normalize/fit/view) lives in
``test_pipeline.py``.
"""
import dataclasses

import pytest


# --- Block merge: PlateReaderData.__or__ ----------------------------------


def _endpoint_block(read):
    """Two-row Fluorescence endpoint block for merge tests."""
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )
    from cdk.instruments.platereader.constants import PlateReaderDataColumn

    df = pd.DataFrame(
        {
            PlateReaderDataColumn.WELL: ["A1", "A2"],
            PlateReaderDataColumn.DATA: [1.0, 2.0],
            PlateReaderDataColumn.READ: [read, read],
            PlateReaderDataColumn.READ_MODALITY: ["Fluorescence"] * 2,
            "Name": ["S1", "S2"],
        }
    )
    return PlateReaderData.create_from_data(
        df,
        metadata_columns=[PlateReaderDataColumn.READ_MODALITY],
        format=PlateReaderDataFormat.ENDPOINT,
    )


def test_or_operator_delegates_to_concat():
    # __or__ is the 2-block convenience form of _concat: identical result.
    # Pinning equality covers every merge semantic (lineage, columns, format)
    # transitively -- __or__ carries no merge logic of its own.
    from cdk.instruments.platereader import PlateReaderData

    a, b = _endpoint_block("GFP"), _endpoint_block("RFP")
    assert (a | b) == PlateReaderData._concat([a, b])


def test_or_operator_non_platereaderdata_raises(kinetic_data):
    # The one branch delegation doesn't reach: __or__ returns NotImplemented
    # for a foreign operand, so Python raises TypeError.
    with pytest.raises(TypeError):
        _ = kinetic_data | 5


# --- Row selection: __getitem__ (boolean mask) and select() ---------------


def test_getitem_boolean_mask_returns_platereaderdata(kinetic_data):
    mask = kinetic_data.data["Type"] == "Standard"
    sub = kinetic_data[mask]
    assert isinstance(sub, type(kinetic_data))
    assert set(sub.data["Type"].unique()) == {"Standard"}
    # Format, lineage, and metadata partition are preserved; index is reset.
    assert sub.format == kinetic_data.format
    assert sub.lineage == kinetic_data.lineage
    assert sub.metadata_columns == kinetic_data.metadata_columns
    assert list(sub.data.index) == list(range(len(sub)))


def test_getitem_slice_returns_platereaderdata(kinetic_data):
    sub = kinetic_data[0:5]
    assert isinstance(sub, type(kinetic_data))
    assert len(sub) == 5


@pytest.mark.parametrize("key", ["Type", ["Type", "Name"], 0])
def test_getitem_label_or_int_key_raises(kinetic_data, key):
    # Column/positional access must go through `.data`, not `[...]`.
    with pytest.raises(TypeError):
        kinetic_data[key]


def test_getitem_empty_selection_raises(kinetic_data):
    mask = kinetic_data.data["Type"] == "Nonexistent"
    with pytest.raises(ValueError):
        kinetic_data[mask]


def test_platereaderdata_is_not_iterable(kinetic_data):
    # `__iter__ = None` -> clean TypeError instead of the old broken
    # pseudo-iteration (prd[0] -> KeyError).
    with pytest.raises(TypeError):
        iter(kinetic_data)
    with pytest.raises(TypeError):
        list(kinetic_data)


def test_select_scalar_field_equality(kinetic_data):
    sub = kinetic_data.select(type="Standard")
    assert isinstance(sub, type(kinetic_data))
    assert set(sub.data["Type"].unique()) == {"Standard"}


def test_select_list_field_is_membership(kinetic_data):
    sub = kinetic_data.select(name=["S1", "S2"])
    assert set(sub.data["Name"].unique()) == {"S1", "S2"}


def test_select_multiple_fields_are_anded(kinetic_data):
    sub = kinetic_data.select(type="Sample", name="S1")
    assert set(sub.data["Type"].unique()) == {"Sample"}
    assert set(sub.data["Name"].unique()) == {"S1"}


def test_select_modality_accepts_str(kinetic_data):
    # Whole fixture is Fluorescence, so this selects everything.
    sub = kinetic_data.select(modality="Fluorescence")
    assert len(sub) == len(kinetic_data)


def test_select_no_fields_raises(kinetic_data):
    with pytest.raises(TypeError):
        kinetic_data.select()


def test_select_explicit_none_is_not_provided(kinetic_data):
    # A field left as None counts as "not provided", so an all-None call is
    # the same as no fields.
    with pytest.raises(TypeError):
        kinetic_data.select(well=None)


def test_select_unknown_field_raises(kinetic_data):
    with pytest.raises(TypeError):
        kinetic_data.select(colour="blue")


def test_select_bad_modality_raises(kinetic_data):
    with pytest.raises(ValueError):
        kinetic_data.select(modality="Flourescence")


def test_select_no_match_raises(kinetic_data):
    with pytest.raises(ValueError):
        kinetic_data.select(type="Nonexistent")


def test_select_missing_column_raises(kinetic_data):
    bare = dataclasses.replace(
        kinetic_data, data=kinetic_data.data.drop(columns=["Type"])
    )
    with pytest.raises(KeyError):
        bare.select(type="Standard")


# --- select_time ----------------------------------------------------------
#
# The synthetic fixture runs 0-6h at 5 min, so 73 timepoints per well and 13
# in a trailing hour.


def _hours(n):
    import pandas as pd

    return pd.Timedelta(n, "h")


def _last_time(d, well=None):
    df = d.data if well is None else d.data[d.data["Well"] == well]
    return df["Time"].max()


def test_select_time_trailing_window_keeps_the_last_hour(kinetic_data):
    sub = kinetic_data.select_time(window_start=_hours(-1))

    assert _last_time(sub) == _last_time(kinetic_data)
    assert sub.data["Time"].min() == _last_time(kinetic_data) - _hours(1)
    # Inclusive on both ends: 13 of the 73 five-minute timepoints.
    assert sub.data["Time"].nunique() == 13


def test_select_time_positive_bounds_are_absolute(kinetic_data):
    sub = kinetic_data.select_time(
        window_start=_hours(1), window_end=_hours(2)
    )

    assert sub.data["Time"].min() == _hours(1)
    assert sub.data["Time"].max() == _hours(2)


def test_select_time_returns_a_plate_reader_data_preserving_provenance(
    kinetic_data,
):
    sub = kinetic_data.select_time(window_start=_hours(-1))

    assert type(sub) is type(kinetic_data)
    # Format is acquisition provenance, not a property of the rows kept.
    assert sub.format == kinetic_data.format
    assert sub.lineage == kinetic_data.lineage
    assert list(sub.data.index) == list(range(len(sub)))


def test_select_time_per_well_differs_when_wells_stop_at_different_times(
    kinetic_data,
):
    """The only case the two modes disagree: a well that stopped early.

    per_well=False measures the window from the END OF THE RUN, so the short
    well contributes nothing; per_well=True measures from each well's own
    last reading, so it keeps its own trailing hour.
    """
    import pandas as pd

    short, full = "A1", "A2"
    end = _last_time(kinetic_data)
    data = kinetic_data.data
    truncated = pd.concat(
        [
            data[(data["Well"] == short) & (data["Time"] <= _hours(2))],
            data[data["Well"] != short],
        ],
        ignore_index=True,
    )
    ragged = dataclasses.replace(kinetic_data, data=truncated)

    by_run = ragged.select_time(window_start=_hours(-1))
    by_well = ragged.select_time(window_start=_hours(-1), per_well=True)

    assert short not in set(by_run.data["Well"])
    assert short in set(by_well.data["Well"])
    # The full-length wells are unaffected by the choice.
    for sub in (by_run, by_well):
        kept = sub.data[sub.data["Well"] == full]["Time"]
        assert kept.min() == end - _hours(1)
        assert kept.max() == end


def test_select_time_per_well_agrees_when_every_well_is_complete(
    kinetic_data,
):
    by_run = kinetic_data.select_time(window_start=_hours(-1))
    by_well = kinetic_data.select_time(window_start=_hours(-1), per_well=True)

    assert by_run.data.equals(by_well.data)


def test_select_time_chains_with_select(kinetic_data):
    chained = kinetic_data.select(type="Standard").select_time(
        window_start=_hours(-1)
    )

    assert set(chained.data["Type"]) == {"Standard"}
    assert chained.data["Time"].nunique() == 13


def test_select_time_without_bounds_raises(kinetic_data):
    """Mirrors select()'s "needs at least one field"."""
    with pytest.raises(TypeError, match="window_start or window_end"):
        kinetic_data.select_time()


def test_select_time_on_endpoint_data_raises(endpoint_data):
    """select_window is lenient about a missing Time column because it is a
    primitive; select_time follows `select` and treats it as a mistake."""
    with pytest.raises(KeyError, match="Time"):
        endpoint_data.select_time(window_start=_hours(-1))


def test_select_time_empty_selection_raises(kinetic_data):
    with pytest.raises(ValueError):
        kinetic_data.select_time(window_start=_hours(99))


# --- Format inference on create() -----------------------------------------


def _create_frames(*, emission, time=None):
    """Minimal (data, metadata) pair for PlateReaderData.create."""
    import pandas as pd

    from cdk.instruments.platereader.constants import (
        MetadataColumn,
        PlateReaderDataColumn,
    )

    n = len(emission)
    data = pd.DataFrame(
        {
            PlateReaderDataColumn.WELL: ["A1"] * n,
            PlateReaderDataColumn.READ: ["Scan"] * n,
            PlateReaderDataColumn.DATA: [float(i) for i in range(n)],
            PlateReaderDataColumn.EMISSION: emission,
        }
    )
    if time is not None:
        data[PlateReaderDataColumn.TIME] = time
    metadata = pd.DataFrame(
        {
            PlateReaderDataColumn.READ: ["Scan"],
            PlateReaderDataColumn.READ_NAME: ["Scan"],
            PlateReaderDataColumn.READ_MODALITY: ["Fluorescence"],
            MetadataColumn.PLATE_ID: ["P1"],
            MetadataColumn.PLATE_TYPE: ["96 well"],
            MetadataColumn.READER_ID: ["R1"],
            MetadataColumn.READER_TYPE: ["Synergy"],
            MetadataColumn.DATE: [pd.Timestamp("2026-01-01")],
        }
    )
    return data, metadata


def test_create_infers_spectrum_from_varying_wavelengths():
    """A swept Emission column means spectrum. create() used to test only
    for Time, so this frame silently became an endpoint."""
    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )

    data, metadata = _create_frames(emission=[500, 510, 520, 530])
    block = PlateReaderData.create(data, metadata)

    assert block.format == PlateReaderDataFormat.SPECTRUM


def test_create_infers_endpoint_from_constant_wavelength():
    """A single-wavelength read carries a constant Emission column and is
    not a spectrum -- the filter in spectrum_columns is what keeps these
    two cases apart."""
    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )

    data, metadata = _create_frames(emission=[510, 510, 510])
    block = PlateReaderData.create(data, metadata)

    assert block.format == PlateReaderDataFormat.ENDPOINT


def test_create_infers_kinetic_when_time_present():
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )

    data, metadata = _create_frames(
        emission=[510, 510, 510],
        time=pd.to_timedelta([0, 1, 2], unit="h"),
    )
    block = PlateReaderData.create(data, metadata)

    assert block.format == PlateReaderDataFormat.KINETIC


def test_create_explicit_format_overrides_inference():
    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )

    data, metadata = _create_frames(emission=[500, 510, 520])
    block = PlateReaderData.create(data, metadata, format="endpoint")

    assert block.format == PlateReaderDataFormat.ENDPOINT
