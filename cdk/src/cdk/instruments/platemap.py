"""
Platemap loading and validation.

A platemap is a DataFrame where each row represents a well on a plate.

Required columns: Well, Date, Experiment, Name, Type
- Date must be parseable as a timestamp.
- Type should be one of the values in VALID_TYPES; unexpected values are allowed
  but emit a warning.
"""

import io
import logging
from enum import StrEnum
from pathlib import Path

import pandas as pd

from cdk.lib.remote import open_binary, source_suffix

log = logging.getLogger(__name__)

# Platemap format -> the pandas reader that understands it. Each is handed an
# open binary stream, so a local file and a URL take the same path.
_READERS = {
    ".csv": pd.read_csv,
    ".tsv": pd.read_table,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
}


class PlatemapColumn(StrEnum):
    WELL = "Well"
    DATE = "Date"
    EXPERIMENT = "Experiment"
    NAME = "Name"
    TYPE = "Type"


REQUIRED_COLUMNS = set(PlatemapColumn)


class WellType(StrEnum):
    SAMPLE = "Sample"
    POSITIVE_CONTROL = "Positive Control"
    NEGATIVE_CONTROL = "Negative Control"
    STANDARD = "Standard"
    BLANK = "Blank"


VALID_TYPES = frozenset(WellType)

COMMON_RENAME_MAP = {
    "Experiment Name": PlatemapColumn.EXPERIMENT,
    "Sample Type": PlatemapColumn.TYPE,
}


def load_platemap(
    path: Path | str | io.StringIO, sep: str = ","
) -> pd.DataFrame:
    """Load a platemap from a CSV, TSV, or XLSX file.

    Args:
        path: Path to the platemap file, a URL pointing at one, or a StringIO
            object. When a path or URL is provided the format is inferred from
            the extension. When a StringIO is provided the content is read as
            delimited text using ``sep``.
        sep: Delimiter to use when reading a StringIO (default ``","``). Pass
            ``"\\t"`` for tab-separated content. Ignored when ``path`` is a file.

    Returns:
        A DataFrame with one row per well.

    Raises:
        ValueError: If required columns are missing, the file format is unsupported,
            or Date cannot be parsed as timestamps.
    """
    if isinstance(path, io.StringIO):
        df = pd.read_csv(path, sep=sep)
    else:
        ext = source_suffix(path)
        if ext not in _READERS:
            raise ValueError(
                f"Unsupported platemap format {ext!r}. Use .csv, .tsv, or .xlsx."
            )
        with open_binary(path) as handle:
            df = _READERS[ext](handle)

    df = df[[col for col in df.columns if not col.startswith("Unnamed:")]]

    safe_rename = {}
    for src, dst in COMMON_RENAME_MAP.items():
        if src not in df.columns:
            continue
        if dst in df.columns:
            log.warning("Platemap contains columns %r and %r.", src, dst)
        else:
            safe_rename[src] = dst
    df = df.rename(columns=safe_rename)

    if PlatemapColumn.WELL in df.columns:
        n_before = len(df)
        df = df.dropna(subset=[PlatemapColumn.WELL])
        dropped = n_before - len(df)
        if dropped:
            log.debug("Dropped %d row(s) with no Well value.", dropped)

    if PlatemapColumn.WELL in df.columns:
        df[PlatemapColumn.WELL] = df[PlatemapColumn.WELL].str.replace(
            ":", "", regex=False
        )

    if PlatemapColumn.NAME in df.columns:
        df[PlatemapColumn.NAME] = df[PlatemapColumn.NAME].astype(str)

    dates = df[PlatemapColumn.DATE]
    if pd.api.types.is_numeric_dtype(dates):
        # A date written as a bare 20260416 reads as int64, and to_datetime
        # then takes it for nanoseconds since epoch -- 1970-01-01 plus 20ms
        # -- because format= only applies to strings. Render the digits back
        # so the format actually gets a chance to match. Int64 keeps missing
        # values missing rather than turning them into "nan" or "20260416.0".
        dates = dates.astype("Int64").astype(str)
        dates = dates.where(dates != "<NA>", None)

    try:
        df[PlatemapColumn.DATE] = pd.to_datetime(dates, format="mixed")
    except Exception as e:
        raise ValueError(
            f"Platemap 'Date' column could not be parsed as timestamps: {e}"
        ) from e

    validate_platemap(df)

    return df


def validate_platemap(df: pd.DataFrame) -> None:
    """Validate that a DataFrame is a well-formed platemap.

    Args:
        df: DataFrame to validate.

    Raises:
        ValueError: If required columns are missing, wells are duplicated,
            or Date cannot be parsed as timestamps.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Platemap is missing required columns: {sorted(missing)}"
        )

    if PlatemapColumn.WELL in df.columns:
        duplicates = df[PlatemapColumn.WELL][
            df[PlatemapColumn.WELL].duplicated()
        ].tolist()
        if duplicates:
            raise ValueError(
                f"Platemap contains duplicate wells: {duplicates}"
            )

    if not pd.api.types.is_datetime64_any_dtype(df[PlatemapColumn.DATE]):
        raise ValueError(
            f"Platemap 'Date' column must be datetime dtype, got {df[PlatemapColumn.DATE].dtype!r}."
        )

    invalid_types = (
        set(df[PlatemapColumn.TYPE].dropna().unique()) - VALID_TYPES
    )
    if invalid_types:
        log.warning(
            "Platemap 'Type' column contains unexpected values: %s. "
            "Expected one of: %s.",
            sorted(invalid_types),
            sorted(str(v) for v in WellType),
        )


def _well_sample(wells, limit: int = 3) -> str:
    """A few well names, for telling two naming conventions apart."""
    names = sorted(str(w) for w in wells)
    shown = ", ".join(names[:limit])
    return f"{shown}, …" if len(names) > limit else shown


def merge_platemap(data: pd.DataFrame, platemap: pd.DataFrame) -> pd.DataFrame:
    """Merge a platemap into a data DataFrame on the Well column.

    Validates the platemap, checks that ``data`` has a Well column, and
    INNER-merges: wells with no platemap entry are dropped, and named in a
    warning on the way past.

    Dropping rather than keeping them, because keeping them does not work.
    A reader scans every well it is asked to, including the empty ones, so
    unmapped wells are routine -- a 30-well experiment on a 384-well plate
    leaves 354 of them. Carried through, each one holds a row whose Date and
    Experiment are NaN, and those are part of the reference match key
    (``ID_COLUMNS``), so the row matches no blank or standard and turns to
    NaN at the first ``.blank()`` or ``.normalize()`` anyway -- reported
    there as a reference-matching problem rather than an incomplete
    platemap. Dropping here loses the same rows, at the point where the
    reason is still legible.

    Args:
        data: DataFrame containing at minimum a ``Well`` column.
        platemap: Platemap DataFrame to merge in.

    Returns:
        The merged DataFrame, restricted to wells the platemap describes.

    Raises:
        ValueError: If ``data`` has no Well column, if ``platemap`` is
            invalid, or if the two share no wells at all.
    """
    if PlatemapColumn.WELL not in data.columns:
        raise ValueError("`data` is missing required column: 'Well'")

    validate_platemap(platemap)

    platemap_cols = set(platemap.columns) - {PlatemapColumn.WELL}
    already_present = platemap_cols & set(data.columns)
    if already_present:
        log.warning(
            "`data` already contains platemap columns %s — skipping merge.",
            sorted(already_present),
        )
        return data

    data_wells = set(data[PlatemapColumn.WELL])
    platemap_wells = set(platemap[PlatemapColumn.WELL])

    # An inner merge that keeps nothing is a well-naming mismatch ("A1" vs
    # "A01"), not a filter. Say so here rather than handing back an empty
    # frame for the caller to puzzle over -- the same rule `select` and
    # `__getitem__` follow for an empty selection.
    if data_wells and not (data_wells & platemap_wells):
        raise ValueError(
            "Platemap and data share no wells, so the merge would drop every "
            f"row; check the well-name format (data: {_well_sample(data_wells)}"
            f"; platemap: {_well_sample(platemap_wells)})."
        )

    unmatched = data_wells - platemap_wells
    if unmatched:
        log.warning(
            "Wells absent from the platemap and dropped by the merge: %s",
            sorted(str(w) for w in unmatched),
        )

    return data.merge(platemap, on=PlatemapColumn.WELL, how="inner")
