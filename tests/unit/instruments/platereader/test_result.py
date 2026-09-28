# tests/unit/instruments/platereader/test_result.py
"""Tests for the PlateReaderResult container API:

  * block concatenation (``take``, which delegates to ``PlateReaderData._concat``),
  * block selection by modality and by index list,
  * plate lookup (``.plate``) by index and by plate ID,
  * ``len`` / ``repr`` and the key-type guards.

Row-level behavior on a single block -- merge, selection, format inference --
is covered in ``test_data.py``, mirroring the src split of ``result.py`` and
``data.py``. Transform-pipeline behavior (blank/normalize/fit/view) lives in
``test_pipeline.py``.
"""


def test_take_concatenates_blocks_with_uniform_lineage(tmp_path):
    # Build a PlateReaderResult of two raw (empty-lineage) blocks and take all.
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
        PlateReaderResult,
    )
    from cdk.instruments.platereader.constants import (
        MetadataColumn,
        PlateReaderDataColumn,
    )

    def block(read):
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

    meta = pd.DataFrame({MetadataColumn.PLATE_ID: ["P1"]})
    result = PlateReaderResult(
        data=[block("GFP"), block("RFP")],
        _plates=[0, 0],
        metadata=meta,
        source_file=tmp_path / "x.txt",
    )
    merged = result.take()
    assert len(merged) == 4
    assert merged.lineage == ()


def test_take_kinetic_merges_differing_optional_columns_without_warning(
    tmp_path, caplog
):
    # Filter and monochromator kinetic reads legitimately carry different
    # *optional* optics columns (e.g. bandwidth is only meaningful for
    # filter reads). take() must merge them silently -- no error, no
    # warning -- filling NaN for whichever block lacks the column.
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
        PlateReaderResult,
    )
    from cdk.instruments.platereader.constants import (
        MetadataColumn,
        PlateReaderDataColumn,
    )

    def block(read, with_bandwidth):
        columns = {
            PlateReaderDataColumn.WELL: ["A1", "A2"],
            PlateReaderDataColumn.DATA: [1.0, 2.0],
            PlateReaderDataColumn.READ: [read, read],
            PlateReaderDataColumn.READ_NAME: [read, read],
            PlateReaderDataColumn.READ_MODALITY: ["Fluorescence"] * 2,
            PlateReaderDataColumn.TIME: pd.to_timedelta([0, 0], unit="s"),
            MetadataColumn.READER_TYPE: ["Cytation3"] * 2,
            MetadataColumn.READER_ID: ["R1"] * 2,
            MetadataColumn.PLATE_TYPE: ["96"] * 2,
            MetadataColumn.PLATE_ID: ["P1"] * 2,
            MetadataColumn.DATE: ["2026-01-01"] * 2,
            "Name": ["S1", "S2"],
        }
        if with_bandwidth:
            columns["Excitation Bandwidth (nm)"] = [20.0, 20.0]
        df = pd.DataFrame(columns)
        return PlateReaderData.create_from_data(
            df,
            metadata_columns=[PlateReaderDataColumn.READ_MODALITY],
            format=PlateReaderDataFormat.KINETIC,
        )

    meta = pd.DataFrame({MetadataColumn.PLATE_ID: ["P1"]})
    result = PlateReaderResult(
        data=[
            block("GFP-F", with_bandwidth=True),
            block("GFP-M", with_bandwidth=False),
        ],
        _plates=[0, 0],
        metadata=meta,
        source_file=tmp_path / "x.txt",
    )

    with caplog.at_level("WARNING", logger="cdk.instruments.platereader.data"):
        merged = result.take("kinetic")

    assert not any(
        "required columns don't match" in rec.message for rec in caplog.records
    )
    assert len(merged) == 4
    assert "Excitation Bandwidth (nm)" in merged.data.columns
    monochromator_rows = merged.data[merged.data["Read"] == "GFP-M"]
    assert monochromator_rows["Excitation Bandwidth (nm)"].isna().all()


def test_take_warns_instead_of_raising_when_required_columns_differ(
    tmp_path, caplog
):
    # If a block is genuinely missing a required column (e.g. it never got
    # a Read Name), that's worth flagging -- but should not block the
    # merge, since the caller may still want the combined data.
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
        PlateReaderResult,
    )
    from cdk.instruments.platereader.constants import (
        MetadataColumn,
        PlateReaderDataColumn,
    )

    def block(read, with_read_name):
        columns = {
            PlateReaderDataColumn.WELL: ["A1", "A2"],
            PlateReaderDataColumn.DATA: [1.0, 2.0],
            PlateReaderDataColumn.READ: [read, read],
            PlateReaderDataColumn.READ_MODALITY: ["Fluorescence"] * 2,
            "Name": ["S1", "S2"],
        }
        if with_read_name:
            columns[PlateReaderDataColumn.READ_NAME] = [read, read]
        df = pd.DataFrame(columns)
        return PlateReaderData.create_from_data(
            df,
            metadata_columns=[PlateReaderDataColumn.READ_MODALITY],
            format=PlateReaderDataFormat.ENDPOINT,
        )

    meta = pd.DataFrame({MetadataColumn.PLATE_ID: ["P1"]})
    result = PlateReaderResult(
        data=[
            block("GFP", with_read_name=True),
            block("RFP", with_read_name=False),
        ],
        _plates=[0, 0],
        metadata=meta,
        source_file=tmp_path / "x.txt",
    )

    with caplog.at_level("WARNING", logger="cdk.instruments.platereader.data"):
        merged = result.take()

    assert any(
        "required columns don't match" in rec.message for rec in caplog.records
    )
    assert len(merged) == 4


# --- Block/plate selection: take(modality=), take([i]), .plate ------------

# These cover the PlateReaderResult surface that nothing in the repo calls:
# take()'s modality filter and index-list branch, its empty-selection guard,
# and the whole _PlateAccessor. A missing ReadModality import here raised
# NameError on every take(modality=...) call while the suite stayed green.


def _multi_plate_result(tmp_path):
    """Three raw blocks over two plates, mixing Fluorescence and Absorbance.

    plate 0: GFP (fluorescence), OD600 (absorbance)
    plate 1: GFP (fluorescence)
    """
    import pandas as pd

    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
        PlateReaderResult,
    )
    from cdk.instruments.platereader.constants import (
        MetadataColumn,
        PlateReaderDataColumn,
    )

    def block(read, modality):
        df = pd.DataFrame(
            {
                PlateReaderDataColumn.WELL: ["A1", "A2"],
                PlateReaderDataColumn.DATA: [1.0, 2.0],
                PlateReaderDataColumn.READ: [read, read],
                PlateReaderDataColumn.READ_MODALITY: [modality] * 2,
                "Name": ["S1", "S2"],
            }
        )
        return PlateReaderData.create_from_data(
            df,
            metadata_columns=[PlateReaderDataColumn.READ_MODALITY],
            format=PlateReaderDataFormat.ENDPOINT,
        )

    return PlateReaderResult(
        data=[
            block("GFP", "Fluorescence"),
            block("OD600", "Absorbance"),
            block("GFP", "Fluorescence"),
        ],
        _plates=[0, 0, 1],
        metadata=pd.DataFrame({MetadataColumn.PLATE_ID: ["P1", "P2"]}),
        source_file=tmp_path / "x.txt",
    )


def test_take_modality_accepts_str(tmp_path):
    from cdk.instruments.platereader.constants import PlateReaderDataColumn

    merged = _multi_plate_result(tmp_path).take(modality="Fluorescence")

    # Both GFP blocks, neither OD600 row.
    assert len(merged) == 4
    assert set(merged.data[PlateReaderDataColumn.READ]) == {"GFP"}


def test_take_modality_accepts_enum(tmp_path):
    """ReadModality is a StrEnum, so the enum form takes the same
    isinstance(modality, str) branch as the string form -- there is no call
    shape that skips it."""
    from cdk.instruments.platereader.constants import ReadModality

    result = _multi_plate_result(tmp_path)
    by_enum = result.take(modality=ReadModality.FLUORESCENCE)
    by_str = result.take(modality="Fluorescence")

    assert len(by_enum) == len(by_str) == 4
    assert by_enum.data.equals(by_str.data)


def test_take_index_list_selects_those_blocks(tmp_path):
    from cdk.instruments.platereader.constants import PlateReaderDataColumn

    merged = _multi_plate_result(tmp_path).take([0, 2])

    assert len(merged) == 4
    assert set(merged.data[PlateReaderDataColumn.READ]) == {"GFP"}


def test_take_no_matching_blocks_raises(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="No blocks found"):
        _multi_plate_result(tmp_path).take(modality="Luminescence")


def test_plate_accessor_by_index(tmp_path):
    from cdk.instruments.platereader import PlateReaderResult

    plate0 = _multi_plate_result(tmp_path).plate[0]

    assert isinstance(plate0, PlateReaderResult)
    assert len(plate0) == 2  # GFP + OD600


def test_plate_accessor_by_plate_id(tmp_path):
    from cdk.instruments.platereader.constants import PlateReaderDataColumn

    plate1 = _multi_plate_result(tmp_path).plate["P2"]

    assert len(plate1) == 1
    assert set(plate1[0].data[PlateReaderDataColumn.READ]) == {"GFP"}


def test_plate_accessor_unknown_plate_id_raises(tmp_path):
    import pytest

    with pytest.raises(KeyError):
        _multi_plate_result(tmp_path).plate["nope"]


def test_plate_accessor_bad_key_type_raises(tmp_path):
    import pytest

    with pytest.raises(TypeError, match="plate key must be int or str"):
        _multi_plate_result(tmp_path).plate[1.5]


def test_result_len_and_repr(tmp_path):
    result = _multi_plate_result(tmp_path)

    assert len(result) == 3
    text = repr(result)
    assert "3 blocks" in text
    # __repr__ labels each block with the plate it came from.
    assert "P1" in text and "P2" in text


def test_plate_accessor_index_with_no_blocks_raises(tmp_path):
    """An in-range-looking int that no block belongs to is still a miss."""
    import pytest

    with pytest.raises(KeyError):
        _multi_plate_result(tmp_path).plate[99]


def test_result_getitem_bad_key_type_raises(tmp_path):
    import pytest

    with pytest.raises(TypeError, match="indices must be integers or slices"):
        _multi_plate_result(tmp_path)[1.5]


def test_take_modality_skips_blocks_without_the_column(tmp_path):
    """A block carrying no Read Modality column cannot match a modality
    filter, so it is skipped rather than raising."""
    import dataclasses

    from cdk.instruments.platereader.constants import PlateReaderDataColumn

    result = _multi_plate_result(tmp_path)
    bare = result.data[0]
    bare = dataclasses.replace(
        bare,
        data=bare.data.drop(columns=[PlateReaderDataColumn.READ_MODALITY]),
    )
    result = dataclasses.replace(result, data=[bare, *result.data[1:]])

    merged = result.take(modality="Fluorescence")

    # Only the plate-1 GFP block survives; the stripped block is skipped.
    assert len(merged) == 2
