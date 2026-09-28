"""Divide one read by another, contracting the Read axis.

Operates on DataFrames and column names only -- no knowledge of
PlateReaderData or lineage; the object shell owns provenance.

Numerator and denominator rows are paired positionally within a well,
ordered along whichever axis the frame sweeps: wavelength for a spectrum,
Time for a kinetic run, nothing for an endpoint.
"""

from __future__ import annotations

import logging

import pandas as pd

from cdk.instruments.platereader.constants import (
    ID_COLUMNS,
    MetadataColumn,
    PlateReaderDataColumn,
    x_column,
)

log = logging.getLogger(__name__)

READ = PlateReaderDataColumn.READ
TIME = PlateReaderDataColumn.TIME
DATE = MetadataColumn.DATE  # "Start Time"
READER_ID = MetadataColumn.READER_ID


WELL = PlateReaderDataColumn.WELL
DATA_RATIO = PlateReaderDataColumn.DATA_RATIO

# Per-read identity columns that may differ between numerator and denominator.
_IDENTITY_COLS = [
    PlateReaderDataColumn.READ_NAME,
    PlateReaderDataColumn.READ_MODALITY,
    PlateReaderDataColumn.GAIN,
    PlateReaderDataColumn.EXCITATION,
    PlateReaderDataColumn.EXCITATION_BW,
    PlateReaderDataColumn.EXCITATION_OPTICS,
    PlateReaderDataColumn.EMISSION,
    PlateReaderDataColumn.EMISSION_BW,
    PlateReaderDataColumn.EMISSION_OPTICS,
    PlateReaderDataColumn.GEOMETRY,
    PlateReaderDataColumn.READ_HEIGHT,
    PlateReaderDataColumn.ABSORBANCE_WV,
]


def compute_read_ratio(
    df: pd.DataFrame,
    *,
    numerator_read: str,
    denominator_read: str,
    name: str,
    data_col: str = PlateReaderDataColumn.DATA,
) -> pd.DataFrame:
    """Contract the Read axis: pair numerator/denominator rows per format,
    divide, and return a new (smaller) frame with one synthetic composite read.

    Pairing is positional within each (Well [+ baseline]) group, ordered by
    whichever axis the COLUMNS vary along -- wavelength for a spectrum, Time
    for a kinetic run, nothing for an endpoint. The declared format is not
    consulted: a block whose label was downgraded to endpoint while its
    columns still sweep a wavelength pairs at matching wavelength, which is
    meaningful, rather than in stored order, which is not. Mismatched lengths
    truncate to the shorter (inner join) with a warning. The result keeps the numerator rows (hence the numerator's Time);
    the `Read` column is set to `name`, per-read identity columns that differ
    between the two reads become a composite string (or null), shared ones are
    kept, and the quotient lands in `Data_ratio`.
    """
    reads = set(df[READ].astype(str))
    for r in (str(numerator_read), str(denominator_read)):
        if r not in reads:
            raise ValueError(f"Read {r!r} not present; have {sorted(reads)}")

    # Pair WITHIN a well (and session/experiment); Read is excluded because
    # the two reads are exactly what this contracts over.
    group_keys = [k for k in ID_COLUMNS if k != READ and k in df.columns]

    def _indexed(read_value: str) -> pd.DataFrame:
        sub = df[df[READ].astype(str) == str(read_value)].copy()
        # Derived from THIS read's rows, not the whole frame. The frame holds
        # both reads by construction, so a column that is fixed optics within
        # each read but differs between them -- two excitation scans taken at
        # different emissions -- varies across the frame and looks like the
        # swept axis. Sorting by it would order rows by something constant
        # along the actual sweep, silently falling back to stored order.
        order_col = x_column(sub)
        sort_cols = (
            [*group_keys, order_col]
            if order_col in sub.columns
            else group_keys
        )
        # mergesort is the stable one. It matters only when sort_cols is a
        # single column -- pandas applies `kind` only then, routing
        # multi-column sorts through the already-stable lexsort -- which is
        # exactly the endpoint case, where there is no axis and pairing falls
        # back to stored order. Leaving it to quicksort makes "as stored"
        # depend on an internal dispatch rule.
        sub = sub.sort_values(sort_cols, kind="mergesort")
        sub["__pos__"] = sub.groupby(group_keys, dropna=False).cumcount()
        return sub

    num = _indexed(numerator_read)
    den = _indexed(denominator_read)

    merge_keys = [*group_keys, "__pos__"]
    den_small = den[[*merge_keys, data_col]].rename(
        columns={data_col: "__den__"}
    )
    merged = num.merge(den_small, on=merge_keys, how="inner")

    dropped = (len(num) - len(merged)) + (len(den) - len(merged))
    if dropped:
        log.warning(
            "Ratio dropped %d unpaired row(s) (numerator/denominator length "
            "mismatch within a group).",
            dropped,
        )

    out = merged.drop(columns=["__pos__"]).reset_index(drop=True)
    out[DATA_RATIO] = out[data_col] / out["__den__"]
    out = out.drop(columns=["__den__"])

    # Rewrite the composite read identity.
    out[READ] = name
    for col in _IDENTITY_COLS:
        if col not in df.columns:
            continue
        num_vals = num[col].dropna().unique()
        den_vals = den[col].dropna().unique()
        if (
            len(num_vals) == 1
            and len(den_vals) == 1
            and num_vals[0] != den_vals[0]
        ):
            out[col] = f"{num_vals[0]} / {den_vals[0]}"
        elif (
            len(num_vals) == 1
            and len(den_vals) == 1
            and num_vals[0] == den_vals[0]
        ):
            pass  # shared value carried through from numerator rows
        else:
            out[col] = pd.NA
    return out
