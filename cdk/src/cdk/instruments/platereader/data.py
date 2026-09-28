"""PlateReaderData: one normalized block of plate-reader output.

A frozen dataclass holding a long-form frame, the format it was read in,
and the lineage of transforms applied to it. Transforms return new
instances rather than mutating, so a block always describes how it was
made. Loaders construct these; PlateReaderResult collects them.
"""

from __future__ import annotations

import dataclasses
import logging
import operator
from collections.abc import Collection
from dataclasses import dataclass, field

import pandas as pd

from ..platemap import merge_platemap, PlatemapColumn
from ..platemap import REQUIRED_COLUMNS as REQUIRED_PLATEMAP_COLUMNS
from .constants import (
    ID_COLUMNS,
    MetadataColumn,
    PlateReaderDataColumn,
    PlateReaderDataFormat,
    ReadModality,
    DEFAULT_Y_LABELS,
    REQUIRED_DATA_COLUMNS,
    REQUIRED_METADATA_COLUMNS,
    REQUIRED_READ_COLUMNS,
    STANDARD_READ_COLUMNS,
    STANDARD_READ_COLUMNS_BY_MODALITY,
    COLUMN_DISPLAY_ORDER,
    infer_format,
)
from .kinetics import Kinetics
from .lineage import Measurement, Quantity, Transform, measurement_level
from .standardcurve import StandardCurve

log = logging.getLogger(__name__)


_INCLUDE_METADATA_OPTIONS = {"full", "standard", "minimal"}
_MINIMAL_METADATA_COLUMNS = REQUIRED_METADATA_COLUMNS - {
    MetadataColumn.PLATE_TYPE,
    MetadataColumn.DATE,
}

# Friendly kwarg -> canonical column for PlateReaderData.select(). Keeps the
# row-selection API pandas-free for scientists; every field uses isin, so a
# scalar and a list of values behave the same (membership).
_SELECT_FIELDS = {
    "well": PlateReaderDataColumn.WELL,
    "read": PlateReaderDataColumn.READ,
    "read_name": PlateReaderDataColumn.READ_NAME,
    "modality": PlateReaderDataColumn.READ_MODALITY,
    "name": PlatemapColumn.NAME,
    "type": PlatemapColumn.TYPE,
}


@dataclass(frozen=True)
class PlateReaderData:
    data: pd.DataFrame

    platemap_columns: set | frozenset
    metadata_columns: set | frozenset
    format: PlateReaderDataFormat
    lineage: tuple[Transform, ...] = field(default=())

    @classmethod
    def create_from_data(
        cls,
        data: pd.DataFrame,
        metadata_columns: Collection[str],
        format: PlateReaderDataFormat,
    ):
        if data.empty:
            raise ValueError("`data` must not be empty")

        missing = (
            REQUIRED_DATA_COLUMNS
            | REQUIRED_METADATA_COLUMNS
            | REQUIRED_READ_COLUMNS
        ) - set(data.columns)
        if missing:
            log.error(f"`data` is missing required columns: {sorted(missing)}")

        return cls(
            data=data,
            platemap_columns=set(),
            metadata_columns=set(metadata_columns)
            | set([PlateReaderDataColumn.READ]),
            format=format,
        )

    @classmethod
    def create(
        cls,
        data: pd.DataFrame,
        metadata: pd.DataFrame,
        platemap: pd.DataFrame | None = None,
        format: PlateReaderDataFormat | str | None = None,
    ):
        if data.empty:
            raise ValueError("`data` must not be empty")

        missing = REQUIRED_DATA_COLUMNS - set(data.columns)
        if missing:
            raise ValueError(
                f"`data` is missing required columns: {sorted(missing)}"
            )

        missing = (REQUIRED_METADATA_COLUMNS | REQUIRED_READ_COLUMNS) - set(
            metadata.columns
        )
        if missing:
            raise ValueError(
                f"`metadata` is missing required columns: {sorted(missing)}"
            )

        if PlateReaderDataColumn.READ in metadata.columns:
            missing = set(data[PlateReaderDataColumn.READ].unique()) - set(
                metadata[PlateReaderDataColumn.READ].unique()
            )
            if missing:
                log.warning(
                    f"The following reads were missing metadata: {sorted(missing)}"
                )
            metadata_columns = set(metadata.columns)
        else:
            metadata_columns = REQUIRED_METADATA_COLUMNS
            log.warning("There was no associated read metadata!")

        data = data.merge(
            metadata[list(metadata_columns)],
            on=PlateReaderDataColumn.READ,
            how="left",
        )

        if platemap is None:
            # log.warning("No platemap information was passed! Consider adding a platemap if available.")
            platemap_columns = set()
        else:
            data = merge_platemap(data, platemap)
            platemap_columns = set(platemap.columns)

        if isinstance(format, str):
            format = PlateReaderDataFormat(format)

        if format is None:
            format = infer_format(data)

        if (
            format == PlateReaderDataFormat.SPECTRUM
            and PlateReaderDataColumn.READ_MODALITY in data.columns
        ):
            modalities = (
                data[PlateReaderDataColumn.READ_MODALITY].dropna().unique()
            )
            if len(modalities) > 1:
                log.warning(
                    f"Multiple read modalities found in spectrum data ({list(modalities)}); downgrading format to 'endpoint'."
                )
                format = PlateReaderDataFormat.ENDPOINT

        return cls(
            data=data,
            platemap_columns=platemap_columns,
            metadata_columns=metadata_columns,
            format=format,
        )

    def fit_kinetics(
        self,
        data_column: str | None = None,
        fit_function_name: str = "sigmoid_drift",
        group_by=(
            "Experiment",
            "Well",
            PlateReaderDataColumn.READ,
            MetadataColumn.READER_ID,
        ),
        completion_threshold: float = 0.95,
    ) -> "Kinetics":
        from cdk.analysis.utils.kinetics import kinetic_analysis

        col = data_column or self.active_data_column
        results = kinetic_analysis(
            self.data,
            data_column=col,
            group_by=list(group_by),
            fit_function_name=fit_function_name,
            completion_threshold=completion_threshold,
        )
        blank_ref = next(
            (
                t.params.get("blank_name")
                for t in self.lineage
                if t.kind == "blank"
            ),
            None,
        )
        results["Blanked"] = blank_ref
        results["Normalized to"] = self.normalized_to
        if self.is_standardized:
            standardize_t = next(
                t for t in self.lineage if t.kind == "standardize"
            )
            results["Standardized to"] = standardize_t.output_role.name
        return Kinetics(
            results=results,
            source=self,
            data_column=str(col),
            fit_function=fit_function_name,
            group_by=tuple(g for g in group_by if g in self.data.columns),
        )

    @property
    def active_data_column(self) -> str:
        if self.lineage:
            return self.lineage[-1].output_column
        return PlateReaderDataColumn.DATA

    @property
    def is_blanked(self) -> bool:
        return any(t.kind == "blank" for t in self.lineage)

    @property
    def is_normalized(self) -> bool:
        return any(t.kind == "normalize" for t in self.lineage)

    @property
    def is_standardized(self) -> bool:
        return any(t.kind == "standardize" for t in self.lineage)

    @property
    def normalized_to(self) -> str | None:
        for t in reversed(self.lineage):
            if t.kind == "normalize":
                return t.params.get("standard_name")
        return None

    def _active_role(self) -> Measurement | Quantity:
        if self.lineage:
            return self.lineage[-1].output_role
        return Measurement.RAW

    def _check_measurement_gate(self, produces: Measurement) -> None:
        """Refuse to run a measurement-conditioning transform on a Quantity.

        Ordering (RAW < BLANKED < NORMALIZED) is enforced by truncating
        stale downstream entries, not here; this only guards the
        measurement-vs-quantity rule.
        """
        role = self._active_role()
        if isinstance(role, Quantity):
            raise TypeError(
                f"Cannot apply a measurement transform (produces "
                f"{produces}) on a derived quantity column "
                f"('{self.active_data_column}'). "
                "Blank/normalize operate only on the measurement chain."
            )

    def _plan_measurement_truncation(
        self, produces: Measurement
    ) -> tuple[tuple[Transform, ...], list[str]]:
        """Return (kept_lineage, columns_to_drop) for a transform producing
        measurement stage `produces`.

        Drops every existing measurement entry at level >= produces and ALL
        projection (Quantity) entries; keeps lower measurement entries.
        """
        level = measurement_level(produces)
        kept: list[Transform] = []
        dropped: list[str] = []
        for t in self.lineage:
            if isinstance(t.output_role, Quantity):
                dropped.append(t.output_column)
            elif measurement_level(t.output_role) >= level:
                dropped.append(t.output_column)
            else:
                kept.append(t)
        return tuple(kept), dropped

    def _with_measurement_transform(
        self, values, entry: Transform
    ) -> "PlateReaderData":
        """Shared shell: drop the columns this transform invalidates,
        write the new column, append the lineage entry, return a new
        immutable instance."""
        kept, dropped = self._plan_measurement_truncation(entry.output_role)
        if dropped:
            log.warning(
                "Transform producing %s invalidated columns %s; "
                "re-apply downstream transforms if needed.",
                entry.output_role,
                sorted(dropped),
            )
        new_data = self.data.drop(columns=dropped, errors="ignore").assign(
            **{entry.output_column: values}
        )
        return dataclasses.replace(self, data=new_data, lineage=(*kept, entry))

    def _reference_transform(
        self,
        reference_name: str,
        *,
        kind: str,
        name_param: str,
        output_column: str,
        output_role: Measurement,
        combine,
        group_by=ID_COLUMNS,
        per_timepoint: bool = False,
        **window,
    ) -> "PlateReaderData":
        """Shared shell for blank and normalize: compute the reference,
        combine it into the active column, record the lineage entry.

        The two differ only in operator, output column and output role.
        """
        from cdk.analysis.cytosol import reference as _reference

        source_col = self.active_data_column
        reference = _reference.compute_reference_values(
            self.data,
            reference_name,
            source_col=source_col,
            group_by=group_by,
            per_timepoint=per_timepoint,
            **window,
        )
        values = _reference.combine_with_reference(
            self.data, reference, source_col=source_col, combine=combine
        )
        entry = Transform(
            kind=kind,
            source_columns=(source_col,),
            output_column=output_column,
            output_role=output_role,
            params={
                name_param: reference_name,
                "per_timepoint": per_timepoint,
                "group_by": tuple(group_by or ()),
                **{
                    k: str(v)
                    for k, v in _reference.resolve_window(
                        per_timepoint, **window
                    ).items()
                },
            },
        )
        return self._with_measurement_transform(values, entry)

    def compute_reference_values(
        self,
        reference_name: str,
        *,
        group_by=ID_COLUMNS,
        per_timepoint: bool = False,
        **window,
    ):
        """What a named reference actually reads, before anything divides
        or subtracts by it.

        Returns the reference as a Series indexed by its match key, using
        the same defaults ``blank`` and ``normalize`` use, so what you see
        is what they will apply.
        """
        from cdk.analysis.cytosol import reference as _reference

        return _reference.compute_reference_values(
            self.data,
            reference_name,
            source_col=self.active_data_column,
            group_by=group_by,
            per_timepoint=per_timepoint,
            **window,
        )

    def blank(
        self,
        blank_name: str = "Blank",
        *,
        per_timepoint: bool = False,
        group_by=ID_COLUMNS,
        **window,
    ) -> "PlateReaderData":
        """Subtract a named blank reference. Name-based (matches the `Name`
        column). Reads the active measurement column, writes
        `Data_blanked`, appends a BLANKED lineage entry.

        Accepts ``window_start`` / ``window_end``; see
        ``cdk.analysis.cytosol.reference.compute_reference_values`` for the
        bound convention. ``per_timepoint=True`` subtracts the blank
        timepoint by timepoint, which is the remedy for a drifting blank.
        """
        self._check_measurement_gate(Measurement.BLANKED)
        if PlatemapColumn.NAME not in self.data.columns:
            log.warning(
                "No 'Name' column present; cannot look up blank wells."
            )
        return self._reference_transform(
            blank_name,
            kind="blank",
            name_param="blank_name",
            output_column=PlateReaderDataColumn.DATA_BLANKED,
            output_role=Measurement.BLANKED,
            combine=operator.sub,
            group_by=group_by,
            per_timepoint=per_timepoint,
            **window,
        )

    def normalize(
        self,
        standard_name: str,
        *,
        per_timepoint: bool = False,
        group_by=ID_COLUMNS,
        **window,
    ) -> "PlateReaderData":
        """Divide by a named control reference -> dimensionless NORMALIZED
        output. Reads the measurement top-of-stack (blanked if present, else
        raw). Endpoint/kinetic only; spectrum control-well normalization is
        not supported."""
        if self.format == PlateReaderDataFormat.SPECTRUM:
            raise NotImplementedError(
                "normalize() is not supported on spectrum data; use "
                "blank() for background subtraction, or ratio() to "
                "divide one read by another."
            )
        self._check_measurement_gate(Measurement.NORMALIZED)
        if (
            PlatemapColumn.TYPE in self.data.columns
            and not self.is_blanked
            and (self.data[PlatemapColumn.TYPE] == "Blank").any()
        ):
            log.warning(
                "Blank wells exist in the platemap but data is not blanked; "
                "consider calling .blank() before .normalize()."
            )
        return self._reference_transform(
            standard_name,
            kind="normalize",
            name_param="standard_name",
            output_column=PlateReaderDataColumn.DATA_NORMALIZED,
            output_role=Measurement.NORMALIZED,
            combine=operator.truediv,
            group_by=group_by,
            per_timepoint=per_timepoint,
            **window,
        )

    def ratio(
        self,
        numerator_read: str,
        denominator_read: str,
        *,
        name: str | None = None,
    ) -> "PlateReaderData":
        """Divide one read by another, contracting the Read axis.

        Operates on a single block (use ``PlateReaderResult.take`` first to
        merge the two reads). Returns a new immutable instance whose surviving
        rows carry a composite ``Read`` identity and a ``Data_ratio`` column
        with role ``Quantity("Ratio")``.
        """
        name = name or f"{numerator_read} / {denominator_read}"
        from cdk.analysis.cytosol.ratio import compute_read_ratio

        new_data = compute_read_ratio(
            self.data,
            numerator_read=numerator_read,
            denominator_read=denominator_read,
            name=name,
            data_col=self.active_data_column,
        )
        entry = Transform(
            kind="ratio",
            source_columns=(self.active_data_column,),
            output_column=PlateReaderDataColumn.DATA_RATIO,
            output_role=Quantity("Ratio"),
            params={
                "numerator_read": numerator_read,
                "denominator_read": denominator_read,
                "name": name,
            },
        )
        return dataclasses.replace(
            self, data=new_data, lineage=(*self.lineage, entry)
        )

    def fit_standard_curve(
        self,
        known: str,
        *,
        model: str = "linear",
        data_column: str | None = None,
        **window,
    ) -> "StandardCurve":
        """Fit a standard curve over every row with a value in ``known``.

        One-line delegate to ``StandardCurve.fit``; returns a ``StandardCurve``
        (mirrors ``fit_kinetics`` -> ``Kinetics``). The known column picks the
        wells, so each concentration can carry its own ``Name``. One point per
        standard well, averaged over ``window_start`` / ``window_end`` --
        which follow the same convention as ``blank()`` and ``normalize()``,
        trailing hour by default.
        """
        return StandardCurve.fit(
            self,
            known,
            model=model,
            data_column=data_column,
            **window,
        )

    def standardize(
        self, curve: "StandardCurve", *, label: str | None = None
    ) -> "PlateReaderData":
        """Apply a fitted ``StandardCurve``'s inverse to the active column,
        writing the estimate to ``Data_standardized``.

        Its own column rather than the ``known`` one, which is the platemap's
        record of which wells are standards and what they hold. ``label`` is
        the axis label plots use for it; ``None`` gives
        ``"Estimated <known>"``.

        Raises if the active role does not match ``curve.expects`` — consuming
        the wrong stage would yield a physically wrong quantity.
        """
        role = self._active_role()
        if role != curve.expects:
            raise TypeError(
                f"standardize expects active role {curve.expects!r} but the "
                f"active column has role {role!r}."
            )
        values = curve.apply(self.data[self.active_data_column])
        # A curve holds for the read it was fit on. Rows from any other read
        # come back NaN, as blank() and normalize() leave rows with no
        # matching reference.
        read = PlateReaderDataColumn.READ
        if read in self.data.columns and read in curve.points.columns:
            fit_reads = set(curve.points[read].dropna())
            other = ~self.data[read].isin(fit_reads)
            if other.any():
                log.warning(
                    "%d of %d rows are from reads the curve was not fit on "
                    "(%s) and are now NaN.",
                    int(other.sum()),
                    len(other),
                    ", ".join(
                        sorted(
                            str(r) for r in self.data.loc[other, read].unique()
                        )
                    ),
                )
                values = values.mask(other)
        out_col = PlateReaderDataColumn.DATA_STANDARDIZED
        entry = Transform(
            kind="standardize",
            source_columns=(self.active_data_column,),
            output_column=out_col,
            output_role=curve.output,
            params={"model": curve.model, "label": label},
        )
        new_data = self.data.assign(**{out_col: values})
        return dataclasses.replace(
            self, data=new_data, lineage=(*self.lineage, entry)
        )

    @property
    def platemap(self):
        # Order by the frame, not the (unordered) platemap_columns set:
        # merge_platemap preserves the platemap's original column order in
        # data.columns, so intersecting in frame order keeps it intact.
        cols = [c for c in self.data.columns if c in self.platemap_columns]
        return self.data[cols].drop_duplicates(ignore_index=True)

    @property
    def metadata(self):
        # Order by the frame, not the (unordered) metadata_columns set.
        cols = [c for c in self.data.columns if c in self.metadata_columns]
        return self.data[cols].drop_duplicates(ignore_index=True)

    def _ordered_view_columns(
        self,
        wanted: frozenset,
        extra_data_columns: Collection[str] = (),
    ) -> list[str]:
        """Order selected columns by COLUMN_DISPLAY_ORDER, inserting any
        transformed-data columns immediately after raw Data (in the order
        given), then appending leftover platemap design columns."""
        present = wanted & set(self.data.columns)
        cols = [c for c in COLUMN_DISPLAY_ORDER if c in present]
        data_columns = set(self.data.columns)
        extras = [
            c
            for c in extra_data_columns
            if c in data_columns and c not in cols
        ]
        if extras:
            if PlateReaderDataColumn.DATA in cols:
                i = cols.index(PlateReaderDataColumn.DATA) + 1
                cols[i:i] = extras
            else:
                cols = extras + cols
        cols += [
            c
            for c in self.data.columns
            if c not in present
            and c not in extras
            and c in (self.platemap_columns - wanted)
        ]
        return cols

    def _transformed_data_columns(self) -> list[str]:
        """All transformed-data columns present, in lineage order, deduped."""
        return list(dict.fromkeys(t.output_column for t in self.lineage))

    def view(
        self,
        level: str = "standard",
        columns: Collection[str] | None = None,
    ) -> pd.DataFrame:
        if level not in _INCLUDE_METADATA_OPTIONS:
            raise ValueError(f"Unrecognized option for `level`: '{level}'")

        if level == "full":
            # Everything, but ordered: known columns to the left per
            # COLUMN_DISPLAY_ORDER, then any unrecognized columns appended.
            known = set(COLUMN_DISPLAY_ORDER)
            select_columns = [
                c for c in COLUMN_DISPLAY_ORDER if c in self.data.columns
            ] + [c for c in self.data.columns if c not in known]
        elif level == "standard":
            modalities = (
                self.data[PlateReaderDataColumn.READ_MODALITY]
                .dropna()
                .unique()
                if PlateReaderDataColumn.READ_MODALITY in self.data.columns
                else []
            )
            if len(modalities) == 1:
                modality_cols = STANDARD_READ_COLUMNS_BY_MODALITY.get(
                    modalities[0], frozenset()
                )
            else:
                modality_cols = STANDARD_READ_COLUMNS
            wanted = (
                REQUIRED_DATA_COLUMNS
                | REQUIRED_METADATA_COLUMNS
                | REQUIRED_READ_COLUMNS
                | REQUIRED_PLATEMAP_COLUMNS
                | modality_cols
            )
            if self.format == PlateReaderDataFormat.KINETIC:
                wanted = wanted | {PlateReaderDataColumn.TIME}
            # Standard view surfaces every transformed column present.
            select_columns = self._ordered_view_columns(
                wanted, self._transformed_data_columns()
            )
        else:  # 'minimal'
            wanted = (
                REQUIRED_DATA_COLUMNS
                | _MINIMAL_METADATA_COLUMNS
                | REQUIRED_PLATEMAP_COLUMNS
            )
            if self.format == PlateReaderDataFormat.KINETIC:
                wanted = wanted | {PlateReaderDataColumn.TIME}
            elif self.format == PlateReaderDataFormat.SPECTRUM:
                if PlateReaderDataColumn.READ_MODALITY in self.data.columns:
                    read_modality = (
                        self.data[PlateReaderDataColumn.READ_MODALITY]
                        .dropna()
                        .unique()
                    )
                    if (
                        len(read_modality) == 1
                        and read_modality[0]
                        in STANDARD_READ_COLUMNS_BY_MODALITY
                    ):
                        wanted = (
                            wanted
                            | STANDARD_READ_COLUMNS_BY_MODALITY[
                                read_modality[0]
                            ]
                        )
                    elif len(read_modality) > 1:
                        log.warning(
                            "Multiple read modalities found; using full standard read columns for 'minimal' subset."
                        )
                        wanted = wanted | STANDARD_READ_COLUMNS
            # Minimal view surfaces only the active (final) transformed column.
            select_columns = self._ordered_view_columns(
                wanted, [self.active_data_column]
            )
        if columns:
            extra = set(columns) - set(select_columns)
            missing = extra - set(self.data.columns)
            if missing:
                log.warning(
                    f"Requested columns not found in data: {sorted(missing)}"
                )
            select_columns += [c for c in self.data.columns if c in extra]
        return self.data[select_columns]

    def __getitem__(self, key) -> "PlateReaderData":
        """Row-select by boolean mask (or slice) -> a new PlateReaderData,
        preserving format, lineage, and metadata. Use `.data[...]` for
        column access or positional/label indexing of the raw frame."""
        if isinstance(key, (str, int)) or (
            isinstance(key, list) and any(isinstance(k, str) for k in key)
        ):
            raise TypeError(
                "PlateReaderData[...] selects rows by boolean mask and "
                "returns a PlateReaderData; use `.data[...]` for column or "
                "positional access."
            )
        rows = self.data[key]
        if rows.empty:
            raise ValueError("Row selection produced no rows.")
        return dataclasses.replace(self, data=rows.reset_index(drop=True))

    # Explicitly non-iterable: since subscription selects rows, the old-style
    # iteration protocol (prd[0], prd[1], ... until IndexError) would produce
    # a broken iterator. `__iter__ = None` makes iter() raise a clean
    # TypeError instead of silently falling back to __getitem__.
    __iter__ = None

    def __len__(self) -> int:
        return len(self.data)

    @staticmethod
    def _concat(blocks: list["PlateReaderData"]) -> "PlateReaderData":
        """Concatenate same-source blocks into one, unioning columns.

        The single merge primitive: ``__or__`` (the 2-block operator form) and
        ``PlateReaderResult.take`` (the n-ary form) both delegate here.
        ``take`` deliberately passes the whole list rather than folding with
        ``|`` — format resolution and the warnings below run in one pass over
        all blocks, whereas left-associative ``a | b | c`` would run them
        pairwise and could double-fire.

        Merge is only well-defined when lineages match; blocks straight
        out of a PlateReaderResult share an empty/uniform lineage.
        """
        first = blocks[0]
        # Compare lineages by equality, NOT via a set: Transform carries a dict
        # `params` field and is therefore unhashable, so {b.lineage ...} would
        # raise TypeError.
        if any(b.lineage != first.lineage for b in blocks):
            raise ValueError(
                "Cannot concatenate blocks with differing lineages; "
                "merge is only defined for identical transform histories."
            )
        # Only the required schema needs to line up across blocks; optional
        # columns (e.g. modality-specific optics metadata) are allowed to
        # differ, since filter vs. monochromator reads legitimately carry
        # different sets of those (see
        # constants.STANDARD_READ_COLUMNS_BY_MODALITY).
        required = (
            REQUIRED_DATA_COLUMNS
            | REQUIRED_METADATA_COLUMNS
            | REQUIRED_READ_COLUMNS
        )
        if any(b.format == PlateReaderDataFormat.KINETIC for b in blocks):
            required = required | {PlateReaderDataColumn.TIME}
        first_required = set(first.data.columns) & required
        for b in blocks[1:]:
            b_required = set(b.data.columns) & required
            if b_required != first_required:
                log.warning(
                    "Combining PlateReaderData blocks whose required "
                    "columns don't match (%s vs. %s); merged rows for "
                    "the missing columns will be NaN.",
                    sorted(first_required),
                    sorted(b_required),
                )

        _ENDPOINT_SPECTRUM = {
            PlateReaderDataFormat.ENDPOINT,
            PlateReaderDataFormat.SPECTRUM,
        }
        result_format = first.format
        for b in blocks[1:]:
            if b.format == result_format:
                continue
            if {result_format, b.format} == _ENDPOINT_SPECTRUM:
                log.warning(
                    "Combining 'endpoint' and 'spectrum' data; result "
                    "will be 'endpoint'."
                )
                result_format = PlateReaderDataFormat.ENDPOINT
            else:
                raise ValueError(
                    f"Cannot combine read types {result_format} and "
                    f"{b.format}"
                )

        combined = pd.concat(
            [b.data for b in blocks],
            axis=0,
            ignore_index=True,
            sort=False,
        )
        platemap_columns = set().union(*(b.platemap_columns for b in blocks))
        metadata_columns = set().union(*(b.metadata_columns for b in blocks))
        return PlateReaderData(
            data=combined,
            platemap_columns=platemap_columns,
            metadata_columns=metadata_columns,
            format=result_format,
            lineage=first.lineage,
        )

    def __or__(self, other: object) -> "PlateReaderData":
        """Merge two blocks by row union: ``a | b``.

        Convenience 2-block form of ``_concat``; shares its semantics (lineages
        must match, required schema must line up, optional columns union,
        endpoint+spectrum downgrades to endpoint). Self-merge ``a | a`` is
        allowed and duplicates rows. Returns ``NotImplemented`` for a
        non-``PlateReaderData`` operand so Python raises ``TypeError``.
        """
        if not isinstance(other, PlateReaderData):
            return NotImplemented
        return PlateReaderData._concat([self, other])

    @staticmethod
    def _as_select_list(value) -> list:
        """Normalize a select() value to a list. A bare str is a scalar
        (wrapped), not an iterable of characters."""
        if isinstance(value, str) or not isinstance(
            value, (list, tuple, set, pd.Series, pd.Index)
        ):
            return [value]
        return list(value)

    def select(
        self,
        *,
        well=None,
        read=None,
        read_name=None,
        modality=None,
        name=None,
        type=None,
    ) -> "PlateReaderData":
        """Row-select by plain-language keyword fields -> a new
        PlateReaderData (format, lineage, and metadata preserved).

        Each field maps to a column in the underlying frame:

            well       -> Well          name  -> Name
            read       -> Read          type  -> Type
            read_name  -> Read Name     modality -> Read Modality

        Each value may be a single value or a list; a field matches rows whose
        column value is any of them (membership). Multiple fields are AND-ed::

            block.select(modality="Fluorescence")
            block.select(type="Standard", read_name="fluor")
            block.select(read=["fluor:579,616", "od:600"])

        Explicit keyword-only params (so editors can hint them); a field left
        as None is treated as "not provided". Raises TypeError if no field is
        given, KeyError if a field's column is not present (e.g. no platemap
        merged), and ValueError if nothing matches.

        `type` deliberately shadows the builtin (matches the `Type` column);
        the shadow is confined to this method, which never calls `type()`.

        Format is acquisition provenance, not a property of the rows that
        survive: it records what the instrument did, so selection carries it
        over untouched -- a spectrum filtered to one wavelength still
        reports `spectrum`, for the same reason lineage and metadata
        survive. Do not "fix" that by re-inferring.
        """
        provided = {
            key: value
            for key, value in (
                ("well", well),
                ("read", read),
                ("read_name", read_name),
                ("modality", modality),
                ("name", name),
                ("type", type),
            )
            if value is not None
        }
        if not provided:
            raise TypeError(
                "select() needs at least one field; valid fields: "
                f"{sorted(_SELECT_FIELDS)}"
            )
        mask = pd.Series(True, index=self.data.index)
        for key, value in provided.items():
            col = _SELECT_FIELDS[key]
            if col not in self.data.columns:
                raise KeyError(
                    f"Cannot select by '{key}': column '{col}' is not "
                    "present (was a platemap merged?)."
                )
            values = self._as_select_list(value)
            if key == "modality":
                values = [ReadModality(v) for v in values]
            mask &= self.data[col].isin(values)
        return self[mask]

    def select_time(
        self,
        *,
        window_start=None,
        window_end=None,
        per_well: bool = False,
    ) -> "PlateReaderData":
        """Row-select by time window -> a new PlateReaderData (format,
        lineage, and metadata preserved).

        A sibling of `select` rather than a field on it: `select`'s contract
        is membership, and a window is a range predicate with a sign
        convention. Both return a PlateReaderData, so they chain::

            block.select(type="Sample").select_time(
                window_start=pd.Timedelta(-1, "h")
            )

        Bounds follow the reference core's convention, like a Python slice:
        a negative Timedelta is relative to the last timepoint, a positive
        one is absolute from t=0, None is unbounded. Inclusive both ends::

            select_time(window_start=pd.Timedelta(-1, "h"))   the last hour
            select_time(window_end=pd.Timedelta(30, "m"))     up to t=30 min

        `per_well` decides what "the last timepoint" means: the end of the
        RUN (default), or each well's own last reading. They agree unless
        wells stop at different times, which in practice means missing
        readings. The default is the run because "the last hour of the run"
        is the simpler model for a filter; the reference core defaults the
        other way because it summarizes each well's own plateau.

        Format is acquisition provenance, not a property of the rows that
        survive -- filtering a kinetic block to one timepoint still reports
        `kinetic`. See `select`.

        Raises TypeError if both bounds are None (mirroring `select`'s "at
        least one field"), KeyError if there is no Time column, and
        ValueError if nothing matches.
        """
        if window_start is None and window_end is None:
            raise TypeError(
                "select_time() needs window_start or window_end; "
                "both None selects every row."
            )
        if PlateReaderDataColumn.TIME not in self.data.columns:
            raise KeyError(
                "Cannot select by time: no "
                f"'{PlateReaderDataColumn.TIME}' column "
                "(endpoint data has no time axis)."
            )
        from cdk.analysis.cytosol.reference import window_mask

        return self[
            window_mask(
                self.data,
                group_by=([PlateReaderDataColumn.WELL] if per_well else ()),
                window_start=window_start,
                window_end=window_end,
            )
        ]

    @property
    def columns(self):
        return self.data.columns

    @property
    def shape(self):
        return self.data.shape

    def head(self, n: int = 5):
        return self.data.head(n)

    def _modality_label(self) -> tuple[str, str] | None:
        """Return (label, unit) e.g. ('Fluorescence', 'RFU'), or None."""
        if (
            PlateReaderDataColumn.READ_MODALITY in self.data.columns
            and self.data[PlateReaderDataColumn.READ_MODALITY].nunique() == 1
        ):
            modality = (
                self.data[PlateReaderDataColumn.READ_MODALITY]
                .dropna()
                .unique()[0]
            )
            label, unit = DEFAULT_Y_LABELS.get(modality, (None, None))
            if label:
                return label, unit
        return None

    def _y_label(self, y: str) -> str | None:
        """Resolve an axis label/units from the lineage role of column `y`."""
        for t in self.lineage:
            if t.output_column == y:
                role = t.output_role
                if isinstance(role, Quantity):
                    if t.params.get("label"):
                        return t.params["label"]
                    _name = f"Estimated {role.name}"
                    return f"{_name} ({role.units})" if role.units else _name
                if role == Measurement.NORMALIZED:
                    target = self.normalized_to
                    m = self._modality_label()
                    base = f"{m[0]} " if m else ""
                    return (
                        f"{base}Normalized to {target}"
                        if target
                        else f"{base}Normalized"
                    )
        # Raw / blanked: fall back to modality default.
        m = self._modality_label()
        if m:
            return f"{m[0]} ({m[1]})"
        return None

    def plot(
        self,
        x=None,
        y=None,
        hue=PlatemapColumn.NAME,
        kind=None,
        exclude_types: list | None = None,
        **kwargs,
    ):
        """Format-aware one-liner plot. Defaults by format:
        kinetic -> Time line; spectrum -> wavelength line;
        endpoint -> bar."""
        from cdk.analysis.cytosol.plotting import plot_data

        if hue not in self.data.columns:
            log.warning(
                "Column '%s' not found — no platemap loaded? "
                "Falling back to '%s'.",
                hue,
                PlatemapColumn.WELL,
            )
            hue = PlatemapColumn.WELL
        y = y or self.active_data_column
        labels = kwargs.pop("labels", (None, self._y_label(y)))
        return plot_data(
            self.data,
            x=x,
            y=y,
            hue=hue,
            format=self.format,
            exclude_types=exclude_types,
            labels=labels,
            **kwargs,
        )

    def plot_plate(self, **kwargs):
        """Spatial plate-heatmap QC view (legacy plot_plate).

        Loader output usually carries Row/Column, but they are not
        guaranteed (and the synthetic fixture omits them), so derive them
        from Well when absent. x defaults to Time for kinetic data and to a
        categorical ('Name') otherwise, since endpoint/spectrum frames have
        no Time column.
        """
        from cdk.viz import plotting

        df = self.data
        if "Row" not in df.columns or "Column" not in df.columns:
            well = df[PlateReaderDataColumn.WELL].astype(str)
            df = df.assign(
                Row=well.str.extract(r"([A-Za-z]+)")[0],
                Column=well.str.extract(r"(\d+)")[0].astype("Int64"),
            )
        if self.format == PlateReaderDataFormat.KINETIC:
            x = kwargs.pop("x", PlateReaderDataColumn.TIME)
        else:
            x = kwargs.pop("x", "Name")
        return plotting.plot_plate(
            df,
            y=self.active_data_column,
            x=x,
            y_label=self._y_label(self.active_data_column),
            **kwargs,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlateReaderData):
            return NotImplemented
        return (
            self.platemap_columns == other.platemap_columns
            and self.metadata_columns == other.metadata_columns
            and self.format == other.format
            and self.data.shape == other.data.shape
            and set(self.data.columns) == set(other.data.columns)
            and self.data.equals(other.data[self.data.columns])
            and self.lineage == other.lineage
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self):
        # breakpoint()
        if PlateReaderDataColumn.READ_MODALITY in self.data.columns:
            reads_df = self.data[
                [
                    PlateReaderDataColumn.READ,
                    PlateReaderDataColumn.READ_MODALITY,
                ]
            ].drop_duplicates()
            reads = ", ".join(
                reads_df[PlateReaderDataColumn.READ]
                + " ("
                + reads_df[PlateReaderDataColumn.READ_MODALITY].fillna("None")
                + ")"
            )
        else:
            reads = ", ".join(self.data[PlateReaderDataColumn.READ].unique())
        return (
            f"{self.data.shape} {self.format.value} read with reads: {reads}"
        )

    def to_json(
        self,
        output_type: str = "standard",
        cols: Collection[str] | None = None,
    ):
        read_dict = {}

        for name, group in self.data.groupby(
            PlateReaderDataColumn.READ, group_keys=False
        ):
            if cols is None:
                if output_type == "standard":
                    keys = set(self.data.columns) & (
                        REQUIRED_READ_COLUMNS | STANDARD_READ_COLUMNS
                    )
                else:
                    keys = self.data.columns
            else:
                keys = set(self.data.columns) & set(cols)

            read_dict[name] = {k: str(group.iloc[0][k]) for k in keys}
        return {
            "reads": read_dict,
            "columns": list(self.data.columns),
            "rows": len(self.data),
        }
