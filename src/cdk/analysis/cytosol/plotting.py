"""Format-aware plotting dispatch.

One entry point that picks the right chart for the data it is handed:
curves against time for kinetic frames, curves against wavelength for
spectra, bars for endpoints.
"""

import pandas as pd

from cdk.instruments.platemap import PlatemapColumn
from cdk.instruments.platereader.constants import (
    DEFAULT_Y_LABELS,
    PlateReaderDataColumn,
    PlateReaderDataFormat,
    infer_format,
    x_column,
)


_DATA_COLUMNS = {
    PlateReaderDataColumn.DATA,
    PlateReaderDataColumn.DATA_BLANKED,
    PlateReaderDataColumn.DATA_NORMALIZED,
}


def plot_data(
    data: pd.DataFrame,
    x=None,
    y: str = PlateReaderDataColumn.DATA,
    hue: str = PlatemapColumn.NAME,
    format=None,
    labels: tuple = (None, None),
    exclude_types: list | None = None,
    show_plot: bool = False,
    **kwargs,
):
    """Plot a frame with the chart its format calls for.

    Dispatches to plotting.plot_curves for kinetic (x=Time) and spectrum
    (x=wavelength) data, and to plotting.plot_bars for endpoint data.

    format: PlateReaderDataFormat override; inferred from data columns if None.
    """
    from cdk.viz import plotting

    if format is None:
        format = infer_format(data)

    # Auto-facet by Read when multiple reads are present and no facet is set.
    col = kwargs.get("col")
    row = kwargs.get("row")
    # if (
    #     PlateReaderDataColumn.READ in data.columns
    #     and data[PlateReaderDataColumn.READ].nunique() > 1
    #     and col != PlateReaderDataColumn.READ
    #     and row != PlateReaderDataColumn.READ
    # ):
    #     kwargs["col"] = PlateReaderDataColumn.READ

    # Resolve y-label from the y column name or read modality.
    y_label = labels[1]
    if y_label is None:
        y_label = y
        if y in _DATA_COLUMNS:
            if (
                PlateReaderDataColumn.READ_MODALITY in data.columns
                and data[PlateReaderDataColumn.READ_MODALITY].nunique() == 1
            ):
                modality = (
                    data[PlateReaderDataColumn.READ_MODALITY]
                    .dropna()
                    .unique()[0]
                )
                label, unit = DEFAULT_Y_LABELS.get(modality, (None, None))
                if label:
                    if y != PlateReaderDataColumn.DATA:
                        unit = (
                            f"{unit}, blanked"
                            if y == PlateReaderDataColumn.DATA_BLANKED
                            else "Normalized"
                        )
                    y_label = f"{label} ({unit})"

    if exclude_types is not None:
        rows = data[~data[PlatemapColumn.TYPE].isin(exclude_types)]
    else:
        rows = data

    resolved_labels = (labels[0], y_label)

    # Format decides curves vs bars -- the one distinction that genuinely is
    # about format. The x axis is per-format too, and deliberately NOT a bare
    # x_column(data): that would put a wavelength on an endpoint's bar chart
    # (endpoint blocks read at several wavelengths are common -- 14 of the
    # fixtures), and would prefer a between-read wavelength over Time on a
    # kinetic frame whose reads sit at different emissions.
    if format == PlateReaderDataFormat.KINETIC:
        x = x or PlateReaderDataColumn.TIME
    elif format == PlateReaderDataFormat.SPECTRUM:
        # x_column falls back to Time when nothing sweeps, which is the more
        # useful axis for a spectrum reduced to a single wavelength; Emission
        # remains the last resort.
        x = x or x_column(rows) or PlateReaderDataColumn.EMISSION
    else:
        x = x or PlatemapColumn.NAME

    draw = (
        plotting.plot_bars
        if format == PlateReaderDataFormat.ENDPOINT
        else plotting.plot_curves
    )
    return draw(
        rows,
        x=x,
        y=y,
        hue=hue,
        labels=resolved_labels,
        show_plot=show_plot,
        **kwargs,
    )
