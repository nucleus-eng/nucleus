"""PlateReaderResult: the collection a loader returns.

One entry per read configuration found in the file, plus the metadata and
platemap they share. A Sequence of PlateReaderData blocks: index it, slice
it, reach a plate through .plate, or reduce it to a single block with
.take().
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

import pandas as pd

from .constants import (
    MetadataColumn,
    PlateReaderDataColumn,
    PlateReaderDataFormat,
    ReadModality,
)
from .data import PlateReaderData

log = logging.getLogger(__name__)


class _PlateAccessor:
    def __init__(self, result: PlateReaderResult):
        self._result = result

    def __getitem__(self, key) -> PlateReaderResult:
        if isinstance(key, int):
            plate_idx = key
        elif isinstance(key, str):
            matches = self._result.metadata.index[
                self._result.metadata[MetadataColumn.PLATE_ID] == key
            ].tolist()
            if not matches:
                raise KeyError(key)
            plate_idx = matches[0]
        else:
            raise TypeError(
                f"plate key must be int or str, not {type(key).__name__}"
            )
        indices = [
            i for i, p in enumerate(self._result._plates) if p == plate_idx
        ]
        if not indices:
            raise KeyError(key)
        return self._result[indices[0] : indices[-1] + 1]


@dataclass(frozen=True)
class PlateReaderResult(Sequence[PlateReaderData]):
    data: list[PlateReaderData]
    _plates: list[int]
    metadata: pd.DataFrame
    source_file: Path | str
    platemap: pd.DataFrame | None = field(default=None, compare=True)

    @overload
    def __getitem__(self, key: int) -> PlateReaderData: ...

    @overload
    def __getitem__(self, key: slice) -> PlateReaderResult: ...

    def __getitem__(
        self, key: int | slice
    ) -> PlateReaderData | PlateReaderResult:
        if isinstance(key, int):
            return self.data[key]
        elif isinstance(key, slice):
            sliced_data = self.data[key]
            sliced_plates = self._plates[key]
            unique = sorted(set(sliced_plates))
            remap = {old: new for new, old in enumerate(unique)}
            return PlateReaderResult(
                data=sliced_data,
                _plates=[remap[p] for p in sliced_plates],
                metadata=self.metadata.iloc[unique].reset_index(drop=True),
                source_file=self.source_file,
                platemap=self.platemap,
            )
        raise TypeError(
            f"indices must be integers or slices, not {type(key).__name__}"
        )

    def __len__(self) -> int:
        return len(self.data)

    @property
    def plate(self) -> _PlateAccessor:
        return _PlateAccessor(self)

    def take(
        self,
        which: list[int] | PlateReaderDataFormat | str | None = None,
        *,
        modality: ReadModality | str | None = None,
    ) -> PlateReaderData:
        if which is None:
            items = list(self.data)
        else:
            if isinstance(which, str):
                which = PlateReaderDataFormat(which)
            if isinstance(which, PlateReaderDataFormat):
                items = [d for d in self.data if d.format == which]
            else:
                items = [self.data[i] for i in which]

        if modality is not None:
            if isinstance(modality, str):
                modality = ReadModality(modality)
            filtered = []
            for item in items:
                if (
                    PlateReaderDataColumn.READ_MODALITY
                    not in item.data.columns
                ):
                    continue
                mask = (
                    item.data[PlateReaderDataColumn.READ_MODALITY] == modality
                )
                if mask.any():
                    filtered.append(item[mask])
            items = filtered

        if not items:
            raise ValueError(
                f"No blocks found for which={which!r}, modality={modality!r}"
            )
        return PlateReaderData._concat(items)

    # def metadata(self) -> pd.DataFrame:
    #     return pd.concat([d.metadata for d in self.data]).drop_duplicates()

    def __repr__(self):
        repr_str = (
            f"PlateReaderResult with the following {len(self.data)} blocks:\n"
        )
        repr_str += "\n".join(
            [
                f"{i}: {d} (Plate '{self.metadata.loc[p, MetadataColumn.PLATE_ID]}')"
                for i, (d, p) in enumerate(zip(self.data, self._plates))
            ]
        )
        return repr_str
