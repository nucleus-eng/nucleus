"""StandardCurve: a calibration model fitted to the standard wells.

A small frozen value object mirroring Kinetics: it holds the fitted model and
a back-pointer to the data it was fit on, and is consumed by
PlateReaderData.standardize. All math is delegated to the CalibrationModel
registry in cdk.analysis.utils.fitting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..platemap import PlatemapColumn
from .constants import ID_COLUMNS, PlateReaderDataColumn
from .lineage import Measurement, Quantity
from cdk.analysis.utils.fitting import (
    CALIBRATION_MODELS,
    FitResult,
    fit_standard_curve,
)

if TYPE_CHECKING:
    from .data import PlateReaderData

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandardCurve:
    model: str
    result: FitResult  # the fitted model (mirrors Kinetics.results)
    expects: Measurement | Quantity
    output: Quantity
    source: "PlateReaderData"
    points: pd.DataFrame  # what was fit: one row per standard well
    data_column: str  # the column fit, which need not be the active one
    window: dict  # resolved bounds, for provenance

    @classmethod
    def fit(
        cls,
        data: "PlateReaderData",
        known: str,
        *,
        model: str = "linear",
        data_column: str | None = None,
        window_start="auto",
        window_end=None,
    ) -> "StandardCurve":
        """Fit a standard curve over every row with a value in ``known``.

        The known column is also what picks the wells: a well with no known
        value is not part of the curve. So each concentration can carry its
        own ``Name``, and the curve still finds all of them.

        Each standard WELL contributes one point, averaged over the time
        window -- so a known value read in three wells gives three points,
        and a kinetic block does not get one point per timepoint. The well
        is the replicate unit for the same reason it is in ``blank()``: a
        well's own offset does not shrink however long you watch it, so
        only more wells reduce it. Weighting the rows instead would land on
        the identical fit anyway, since every row of a well shares its
        ``known`` value, and would leave read noise in the residual.

        Accepts ``window_start`` / ``window_end``; see
        ``cdk.analysis.cytosol.reference.compute_reference_values`` for the
        bound convention. The default reads the trailing hour, as
        ``blank()`` and ``normalize()`` do; pass ``window_start=None`` for
        the whole run. Endpoint blocks have no Time axis, so the window is
        a no-op there.
        """
        from cdk.analysis.cytosol import reference as _reference

        if known not in data.data.columns:
            raise ValueError(f"No {known!r} column to read known values from.")
        col = data_column or data.active_data_column
        role = next(
            (t.output_role for t in data.lineage if t.output_column == col),
            Measurement.RAW,
        )
        # Resolved once, then used for BOTH the collapse and the record, so
        # what the curve reports is what the fit actually read.
        bounds = _reference.resolve_window(
            window_start=window_start, window_end=window_end
        )
        rows = data.data[data.data[known].notna()]
        if rows.empty:
            raise ValueError(
                f"Column {known!r} has no values; fill it in for the "
                "standard wells."
            )
        # One curve per read, as blank() and normalize() match their
        # reference on Read: a line through two gains describes neither.
        read = PlateReaderDataColumn.READ
        if read in rows.columns and rows[read].nunique() > 1:
            reads = sorted(str(r) for r in rows[read].dropna().unique())
            raise ValueError(
                f"Standard wells span {len(reads)} reads ({', '.join(reads)}); "
                "fit one at a time with select(read=...)."
            )
        # `known` and `Name` join the group key so they come back as index
        # levels rather than needing a join; being constant within a well,
        # they split no group. Keeping Name lets the points be told apart
        # by condition, one Name per concentration.
        name = (
            (PlatemapColumn.NAME,)
            if PlatemapColumn.NAME in rows.columns
            else ()
        )
        points = _reference.compute_window_means(
            rows,
            source_col=col,
            group_by=(*ID_COLUMNS, known, *name),
            **bounds,
        ).reset_index()
        # A well with no readings in the window (over range, say) averages
        # to NaN. Leave it out and say so, rather than fitting through it.
        unread = points[col].isna()
        if unread.any():
            wells = sorted(
                {
                    str(w)
                    for w in points.loc[unread, PlateReaderDataColumn.WELL]
                }
            )
            log.warning(
                "Standard well(s) %s have no readings in the window "
                "(over range?); left out of the fit.",
                ", ".join(wells),
            )
            points = points[~unread].reset_index(drop=True)
        if points[known].nunique() < 2:
            raise ValueError(
                f"Only {points[known].nunique()} {known!r} value(s) have "
                "readings in the window; a curve needs two. Pick another "
                "read or widen the window."
            )
        return cls(
            model=model,
            result=fit_standard_curve(
                points, known, data_column=col, model=model
            ),
            expects=role,
            output=Quantity(known),
            source=data,
            points=points,
            data_column=col,
            window=bounds,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StandardCurve):
            return NotImplemented
        return (
            self.model == other.model
            and self.expects == other.expects
            and self.output == other.output
            and self.data_column == other.data_column
            and self.window == other.window
            and self.result.function_name == other.result.function_name
            and np.array_equal(self.result.params, other.result.params)
            and self.points.shape == other.points.shape
            and set(self.points.columns) == set(other.points.columns)
            and self.points.equals(other.points[self.points.columns])
        )

    __hash__ = None  # type: ignore[assignment]

    def summary(self) -> pd.DataFrame:
        """Fit parameters and R^2 as a frame, for reading in a notebook.

        ``print(curve.result)`` is the quick look; this is the tabular one.
        """
        values = dict(zip(self.result.param_names, self.result.params))
        values["r_squared"] = self.result.r_squared
        return pd.DataFrame({"value": values})

    def apply(self, series: pd.Series) -> pd.Series:
        m = CALIBRATION_MODELS[self.model]
        values = m.invert(series.to_numpy(dtype=float), self.result.params)
        return pd.Series(values, index=series.index)

    def plot(self, **kwargs):
        """Wells, mean +/- SD and the fitted model, as a seaborn FacetGrid.

        Thin forwarder to ``cdk.viz.plotting.plot_standard_curve``, which
        documents the knobs (``hue``, ``col``, ``show_points``,
        ``show_error_bars``, ``annotate``, ``labels``, ``facet_kws``).
        """
        from cdk.viz import plotting

        return plotting.plot_standard_curve(self, **kwargs)
