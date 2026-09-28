"""Reference-based conditioning for plate-reader frames.

Blank and normalize both answer the same two questions: which wells are the
reference, and over which timepoints do we read them? Those are the two
knobs here -- a time ``window`` and ``per_timepoint`` -- and they compose,
so one implementation serves kinetic, endpoint and spectrum data. Format
never selects an algorithm; it only decides which columns exist.

The reference value itself is the scientifically interesting part, so it is
computed by its own function you can call and print, rather than being
buried inside the transform.
"""

import logging
import operator
from collections.abc import Sequence

import pandas as pd

from cdk.instruments.platemap import PlatemapColumn
from cdk.instruments.platereader.constants import (
    ID_COLUMNS,
    PlateReaderDataColumn,
    spectrum_columns,
)

log = logging.getLogger(__name__)

TIME = PlateReaderDataColumn.TIME
DATA = PlateReaderDataColumn.DATA


# window_start's default depends on per_timepoint, so it cannot be a literal.
# "auto" says that in a tooltip, and leaves None free to mean "unbounded".
AUTO = "auto"


def _resolve_window_start(window_start, per_timepoint):
    """window_start's default: the trailing hour when collapsing the time
    axis, the full trace when matching per timepoint."""
    if isinstance(window_start, str):
        if window_start != AUTO:
            raise ValueError(
                f"window_start must be a Timedelta, None, or '{AUTO}'; "
                f"got '{window_start}'"
            )
        return None if per_timepoint else pd.Timedelta(-1, "h")
    return window_start


def resolve_window(per_timepoint=False, **window):
    """The bounds a call will actually use, for recording in lineage.

    Callers that forward window keyword arguments cannot see through the
    default, and "<unset>" in a provenance record helps nobody.
    """
    return {
        "window_start": _resolve_window_start(
            window.get("window_start", AUTO), per_timepoint
        ),
        "window_end": window.get("window_end"),
    }


def _window_is_a_no_op(df, window_start, window_end) -> bool:
    """No Time axis, or no bounds -- every row is inside the window.

    Shared by ``window_mask`` and ``select_window`` so the two cannot drift
    on what counts as unbounded.
    """
    return TIME not in df.columns or (
        window_start is None and window_end is None
    )


def window_mask(
    df, *, group_by=None, window_start=None, window_end=None
) -> pd.Series:
    """The boolean mask ``select_window`` applies, as a Series over ``df``.

    Split out for callers that need the mask rather than a filtered frame:
    ``PlateReaderData.select_time`` hands it to ``__getitem__``, which does
    its own empty check, index reset and dataclass rebuild. Returning the
    mask also keeps it aligned to ``df.index`` by construction, where
    recovering one from a filtered frame would over-select on the duplicate
    index labels a concatenated frame can carry.

    Lenient, matching ``select_window``: an all-True mask when there is no
    Time column or no bounds. Callers wanting those cases to be errors check
    before calling -- ``select_time`` does.
    """
    if _window_is_a_no_op(df, window_start, window_end):
        return pd.Series(True, index=df.index)

    keys = [k for k in (group_by or []) if k in df.columns and k != TIME]
    if keys:
        end = df.groupby(keys, dropna=False)[TIME].transform("max")
    else:
        end = pd.Series(df[TIME].max(), index=df.index)

    zero = pd.Timedelta(0)
    mask = pd.Series(True, index=df.index)
    if window_start is not None:
        lower = end + window_start if window_start < zero else window_start
        mask &= df[TIME] >= lower
    if window_end is not None:
        upper = end + window_end if window_end < zero else window_end
        mask &= df[TIME] <= upper
    return mask


def select_window(df, *, group_by=None, window_start=None, window_end=None):
    """Restrict rows to a per-group time window.

    Bounds resolve against each group's OWN last timepoint: a negative
    Timedelta is relative to that end (-1h is "the last hour"), a positive
    one is absolute, None is unbounded. Inclusive on both ends.

    Returns a subset of ``df``; frames with no Time column come back whole.
    """
    # Returned rather than masked, so the no-op path keeps returning `df`
    # itself: an all-True mask would hand back a copy.
    if _window_is_a_no_op(df, window_start, window_end):
        return df
    return df[
        window_mask(
            df,
            group_by=group_by,
            window_start=window_start,
            window_end=window_end,
        )
    ]


def _well_labels(index, unit):
    """Well names out of a group index, for messages -- the rest of the
    group key (date, reader, read) is noise to whoever reads the warning."""
    if PlatemapColumn.WELL in unit:
        level = index.get_level_values(PlatemapColumn.WELL)
        return sorted({str(v) for v in level})
    return sorted({str(v) for v in index})


def _warn_on_stale_references(rows, unit, match_by):
    """Warn when one reference well stopped well before its peers.

    Windowing is per-well by design ("the last hour of each well"), so a
    well that ended early still contributes -- but its window covers a
    different phase of the run, which is worth saying out loud.
    """
    if TIME not in rows.columns or not unit or not match_by:
        return
    ends = rows.groupby(unit, dropna=False)[TIME].max()
    if ends.empty:
        return
    lag = ends.groupby(level=match_by).transform("max") - ends
    tol = rows.groupby(unit, dropna=False)[TIME].diff().median()
    if pd.isna(tol):
        return
    stale = lag[lag > tol]
    if len(stale):
        log.warning(
            "Reference well(s) %s stopped up to %s before the rest of their "
            "group; their window covers a different phase of the run.",
            _well_labels(stale.index, unit),
            lag.max(),
        )


def compute_window_means(
    rows,
    *,
    source_col=DATA,
    group_by=ID_COLUMNS,
    per_timepoint=False,
    window_start=AUTO,
    window_end=None,
) -> pd.Series:
    """One mean per replicate unit, over the window. Indexed by the unit.

    The first half of ``compute_reference_values``, which then averages
    these across wells. Split out because a standard curve wants to stop
    here: it needs the wells kept apart, as several points at each known
    value, where a blank wants them collapsed into one number.

    Averages every row it is handed; choosing them is the caller's job.
    ``compute_reference_values`` picks a reference by name, a standard
    curve picks the rows that carry a known value.

    The unit is ``group_by`` minus Time (so the window resolves against
    each well's own end) plus any wavelength columns (so a spectrum stays
    per-wavelength). ``per_timepoint`` adds Time back afterwards, giving
    one value per unit per timepoint.

    See ``compute_reference_values`` for the window convention and for why
    the well is the replicate unit.
    """
    window_start = _resolve_window_start(window_start, per_timepoint)

    # The replicate unit: one reference reading per entry, Time excluded so
    # the window can be resolved against each well's own end. group_by=None
    # is NO grouping -- the six-column unit is the signature's literal
    # default, so None is free to mean here what it means in select_window.
    unit = [c for c in (group_by or ()) if c in rows.columns and c != TIME]
    # Spectrum references are per-wavelength regardless of per_timepoint.
    unit += [c for c in spectrum_columns(rows) if c not in unit]

    rows = select_window(
        rows,
        group_by=unit,
        window_start=window_start,
        window_end=window_end,
    )
    if rows.empty:
        raise ValueError(
            f"Window [{window_start}, {window_end}] left no rows; "
            "widen it or pass window_start=None"
        )

    _warn_on_stale_references(
        rows, unit, [c for c in unit if c != PlatemapColumn.WELL]
    )

    if per_timepoint and TIME in rows.columns:
        unit = [*unit, TIME]

    if not unit:
        return pd.Series([rows[source_col].mean()], name=source_col)
    return rows.groupby(unit, dropna=False)[source_col].mean()


def compute_reference_values(
    df,
    reference_name,
    *,
    source_col=DATA,
    group_by=ID_COLUMNS,
    per_timepoint=False,
    window_start=AUTO,
    window_end=None,
    name_col=PlatemapColumn.NAME,
) -> pd.Series:
    """The reference table, as a Series indexed by the match key.

    Means within each replicate unit (one value per reference well), then
    across replicate wells. The well is the unit because a well's own
    offset -- pipetting volume, position in the plate, optical path -- is
    fixed for that well and does not shrink however long you watch it;
    only averaging over more WELLS reduces it. So the sample size is the
    well count, and each well enters once.

    Weighting wells by how many rows they contributed (which is what a
    flat mean over rows does) would assume that between-well variation is
    zero. It is not: on the Fluorescein standards in the test fixtures the
    spread between well means is about as large as the read noise within
    them. Row-weighting a frame where one of three wells lost most of its
    readings spends that replicate -- the three contribute as roughly two
    and a half.

    In practice this rarely bites: the reader scans the whole plate each
    cycle, so every well has the same row count and both estimators agree
    exactly. Counts differ only when readings are missing.

    ``per_timepoint`` decides whether Time joins the match key, and so how
    many axes collapse. False (the default) reduces both: each well is
    averaged over the window, then the wells are averaged, giving one
    scalar broadcast across the run. True reduces only the well axis --
    there is one reading per well per timepoint, so the per-well stage has
    nothing to average -- giving one value per timepoint, which is what a
    drifting blank needs. Either way the wells ARE averaged; the across-well
    mean always runs. Wavelength columns are always matched too, so a
    spectrum reference stays per-wavelength in both modes.

    window_start, window_end : pd.Timedelta | None
        Which timepoints the reference is read from, inclusive on both
        ends. Negative is relative to each well's own last timepoint,
        positive is absolute from t=0, None is unbounded -- the same
        convention as a Python slice, where x[-5:] is the last five::

            window_start=-1h                 the last hour of each well
            window_end=-10min                up to 10 min before the end
            window_start=1h, window_end=3h   absolute, t=1h to t=3h

        The window means something different in each mode, which is why
        its default adapts. Collapsing, it is the interval the reference
        is SUMMARIZED over, and the last hour is the usual choice because
        a standard that is itself a reaction has reached its plateau by
        then. Per timepoint, it is a restriction on which rows can be
        referenced AT ALL: rows outside it have no reference and come back
        NaN, with a warning. That is the intended way to say "the standard
        was still settling for the first ten minutes, so do not normalize
        those points" -- and it is why the default there is the whole run,
        since the alternative would declare most of every run
        un-referenceable before being asked to.

        Hence the default "auto": the last hour when collapsing, the whole
        run per timepoint. Pass None, or a bound of your own, to override.
    """
    if name_col not in df.columns:
        raise KeyError(
            f"No '{name_col}' column to find reference '{reference_name}' in; "
            "load a platemap, or pass name_col="
        )
    rows = df[df[name_col] == reference_name]
    if rows.empty:
        available = sorted(df[name_col].dropna().unique())
        raise ValueError(
            f"No rows named '{reference_name}' in column '{name_col}'; "
            f"found {available}"
        )

    per_unit = compute_window_means(
        rows,
        source_col=source_col,
        group_by=group_by,
        per_timepoint=per_timepoint,
        window_start=window_start,
        window_end=window_end,
    )
    # Then across replicate wells. The unit is carried on the index, so the
    # match key is what is left of it once the well is dropped.
    match_by = [
        n
        for n in (per_unit.index.names or [])
        if n is not None and n != PlatemapColumn.WELL
    ]
    if not match_by:
        return pd.Series([per_unit.mean()], name=source_col)
    return per_unit.groupby(level=match_by).mean().rename(source_col)


def combine_with_reference(df, reference, *, source_col, combine) -> pd.Series:
    """Join ``reference`` back onto ``df`` and apply ``combine``.

    A LEFT join: rows whose group has no reference become NaN and are
    warned about, never silently dropped. Returns a Series indexed like
    ``df``.
    """
    names = [n for n in (reference.index.names or []) if n is not None]
    if not names:
        # A single scalar reference, broadcast across every row.
        values = pd.Series(reference.iloc[0], index=df.index)
    else:
        values = df.join(reference.rename("_reference"), on=names)[
            "_reference"
        ]

    unmatched = int(values.isna().sum())
    if unmatched:
        log.warning(
            "%d of %d rows had no matching reference and are now NaN; "
            "matched on %s.",
            unmatched,
            len(df),
            ", ".join(str(n) for n in names) if names else "a single scalar",
        )
    return combine(df[source_col], values)


def blank_data(
    df: pd.DataFrame,
    blank_name: str = "Blank",
    *,
    source_col: str = DATA,
    group_by: Sequence[str] | None = ID_COLUMNS,
    per_timepoint: bool = False,
    window_start=AUTO,
    window_end=None,
) -> pd.DataFrame:
    """Subtract a named blank reference from ``source_col``.

    Returns a copy of ``df`` with a ``Data_blanked`` column added. Rows
    whose group has no blank come back NaN, with a warning.

    ``per_timepoint=False`` collapses the blank to one scalar, so a blank
    that drifts over the run leaves that drift behind in the blanked
    signal. Pass ``per_timepoint=True`` to subtract the blank timepoint by
    timepoint instead, at the cost of inheriting its per-read noise rather
    than averaging it down.
    """
    reference = compute_reference_values(
        df,
        blank_name,
        source_col=source_col,
        group_by=group_by,
        per_timepoint=per_timepoint,
        window_start=window_start,
        window_end=window_end,
    )
    result = df.copy()
    result[PlateReaderDataColumn.DATA_BLANKED] = combine_with_reference(
        df, reference, source_col=source_col, combine=operator.sub
    )
    return result


def normalize_data_to_standards(
    df: pd.DataFrame,
    standard_name: str,
    *,
    source_col: str = DATA,
    group_by: Sequence[str] | None = ID_COLUMNS,
    per_timepoint: bool = False,
    window_start=AUTO,
    window_end=None,
) -> pd.DataFrame:
    """Divide by a named standard to produce a dimensionless column.

    Returns a copy of ``df`` with a ``Data_normalized`` column added. Rows
    whose group has no standard come back NaN, with a warning.
    """
    reference = compute_reference_values(
        df,
        standard_name,
        source_col=source_col,
        group_by=group_by,
        per_timepoint=per_timepoint,
        window_start=window_start,
        window_end=window_end,
    )
    result = df.copy()
    result[PlateReaderDataColumn.DATA_NORMALIZED] = combine_with_reference(
        df, reference, source_col=source_col, combine=operator.truediv
    )
    return result
