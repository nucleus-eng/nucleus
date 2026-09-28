import pandas as pd

pd.set_option("display.float_format", "{:.2f}".format)

import seaborn as sns

import matplotlib.pyplot as plt
import matplotlib.axes

import matplotlib.ticker

import timple
import timple.timedelta

_timple = timple.Timple()
_timple.enable()

import logging

log = logging.getLogger(__name__)

_MAX_TIME_TICKS = 6


def plot_curves(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    labels: tuple = (None, None),
    show_plot: bool = False,
    facet_kws: dict | None = None,
    **kwargs,
) -> sns.FacetGrid:
    """Plot timeseries curves from a DataFrame via seaborn relplot.

    Args:
        data: DataFrame containing the data to plot.
        x: Column name for the x-axis.
        y: Column name for the y-axis.
        hue: Column name for colour coding.
        labels: (x_label, y_label) axis labels; None keeps the column name.
        show_plot: If True, call plt.show() after plotting.
        facet_kws: Dict of kwargs passed to FacetGrid (e.g. {'sharey': False}).
        **kwargs: Additional keyword arguments forwarded to sns.relplot.
    """
    if "row" not in kwargs and "col" in kwargs:
        kwargs.setdefault("col_wrap", min(data[kwargs["col"]].nunique(), 4))
    if facet_kws is not None:
        kwargs["facet_kws"] = facet_kws

    g = sns.relplot(data=data, x=x, y=y, hue=hue, kind="line", **kwargs)
    if pd.api.types.is_timedelta64_dtype(data.get(x)):
        _format_time_axis(g)

    x_label, y_label = labels
    if x_label:
        g.set_xlabels(x_label)
    if y_label:
        g.set_ylabels(y_label)

    # Set simple row and column titles, if we're faceting on row or column.
    # The join means the punctuation only gets added if we have both.
    var_len = max(
        [len(kwargs[var]) for var in ["row", "col"] if var in kwargs] + [0]
    )
    log.debug(f"{var_len=}")
    row_title = (
        f"{{row_var:>{var_len}}}: {{row_name}}" if "row" in kwargs else ""
    )
    col_title = (
        f"{{col_var:>{var_len}}}: {{col_name}}" if "col" in kwargs else ""
    )
    g.set_titles("\n".join(filter(None, [row_title, col_title])))

    if show_plot:
        plt.show()
    return g


def plot_bars(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None = None,
    labels: tuple = (None, None),
    show_plot: bool = False,
    facet_kws: dict | None = None,
    **kwargs,
) -> sns.FacetGrid:
    """Categorical value-per-condition plot (endpoint default)."""
    if facet_kws is not None:
        kwargs["facet_kws"] = facet_kws
    g = sns.catplot(data=data, x=x, y=y, hue=hue, kind="bar", **kwargs)
    x_label, y_label = labels
    if x_label:
        g.set_xlabels(x_label)
    if y_label:
        g.set_ylabels(y_label)
    if show_plot:
        plt.show()
    return g


def plot_plate(
    data: pd.DataFrame,
    y: str,
    x: str = "Time",
    row: str = "Row",
    col: str = "Column",
    hue: str = "Read",
    y_label: str | None = None,
    show_plot: bool = False,
) -> sns.FacetGrid:
    """Spatial plate-heatmap QC view: one mini-plot per well."""
    g = sns.relplot(
        data=data, x=x, y=y, row=row, col=col, hue=hue, kind="line"
    )
    if pd.api.types.is_timedelta64_dtype(data.get(x)):
        _format_time_axis(g)
    if y_label:
        g.set_ylabels(y_label)
    g.set_titles("{row_name}{col_name}")
    if show_plot:
        plt.show()
    return g


def plot_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None = None,
    labels: tuple = (None, None),
    show_plot: bool = False,
    facet_kws: dict | None = None,
    **kwargs,
) -> sns.FacetGrid:
    """Response-vs-variable scatter (numeric x), symmetric with plot_bars."""
    if facet_kws is not None:
        kwargs["facet_kws"] = facet_kws
    g = sns.relplot(data=data, x=x, y=y, hue=hue, kind="scatter", **kwargs)
    if pd.api.types.is_timedelta64_dtype(data.get(x)):
        _format_time_axis(g)
    x_label, y_label = labels
    if x_label:
        g.set_xlabels(x_label)
    if y_label:
        g.set_ylabels(y_label)
    if show_plot:
        plt.show()
    return g


def _plot_fit_panel(
    data,
    *,
    kinetics,
    col,
    data_column,
    fit_function_name,
    x="Time",
    show_data=True,
    show_fit=True,
    annotate=True,
    **kwargs,
):
    """Per-facet overlay: raw scatter + fitted curve + max-velocity tangent +
    completion lines + annotations. Mapped across a FacetGrid by plot_fit_overlay.
    """
    import numpy as np
    from cdk.instruments.platereader.constants import (
        KineticOutput as K,
        PlateReaderDataColumn,
    )
    from cdk.analysis.utils.fitting import FIT_FUNCTIONS

    read = PlateReaderDataColumn.READ
    fit_function = FIT_FUNCTIONS[fit_function_name]
    colors = sns.color_palette("Set2")

    ax = sns.scatterplot(
        data=data,
        x=x,
        y=data_column,
        color=colors[2],
        alpha=0.25 if show_data else 0.0,
    )

    key = (
        data.iloc[0][[col, read]].tolist()
        if read in data.columns
        else data.iloc[0][col]
    )
    try:
        kin = (
            kinetics.loc[tuple(key)]
            if isinstance(key, list)
            else kinetics.loc[key]
        )
    except (KeyError, TypeError):
        return
    if isinstance(kin, pd.DataFrame):
        kin = kin.iloc[0]
    if pd.isna(kin[K.STEADY_STATE]):
        return

    params = np.asarray(kin[K.FIT_PARAMS])
    t_hours = data[x].dt.total_seconds() / 3600.0

    if show_fit and len(params):
        sns.lineplot(
            x=data[x],
            y=fit_function(t_hours, *params),
            linestyle="--",
            color=colors[3],
            ax=ax,
        )

    # Max-velocity tangent through the inflection point. The anchor is the
    # bare-sigmoid midpoint (L/2 = params[0]/2); for sigmoid_drift the linear
    # drift term is added on top below. Anchoring at the *full* fit value
    # fit_function(t0, *params) would already include the drift, so adding it
    # again double-counts it and the tangent misses the V_max point (matches
    # legacy plot_kinetics).
    maxV = kin[K.MAX_VELOCITY]
    maxV_time = kin[K.MAX_VELOCITY_TIME]
    if not pd.isna(maxV) and not pd.isna(maxV_time) and len(params):
        anchor_y = params[0] / 2.0
        if fit_function_name == "sigmoid_drift_offset":
            anchor_y += params[-1]
        tangent = (
            maxV * (data[x] - maxV_time).dt.total_seconds() / 3600.0 + anchor_y
        )
        if fit_function_name in ("sigmoid_drift", "sigmoid_drift_offset"):
            tangent = tangent + params[3] * (t_hours - params[4])
        mask = (tangent > 0) & (tangent < data[data_column].max())
        sns.lineplot(
            x=data[x][mask],
            y=tangent[mask],
            linestyle="--",
            color=colors[1],
            ax=ax,
        )

    # Completion lines.
    ss_time = kin[K.COMPLETION_TIME]
    if not pd.isna(ss_time) and ss_time < data[x].max():
        ax.axvline(ss_time, c=colors[3], linestyle="--")
    ax.axhline(kin[K.STEADY_STATE], c=colors[3], linestyle="--")

    if annotate and not pd.isna(maxV) and len(params):
        # Anchor on the FITTED CURVE, not on a reconstruction of it. params[0]/2
        # is the bare sigmoid midpoint, which omits the offset and the drift, so
        # on a sigmoid_drift(_offset) fit the arrow pointed into empty space
        # beside the tangent it labels. Evaluating the fit is what the tau_lag
        # annotation below already does.
        ax.annotate(
            f"$V_{{max}}=$ {maxV:.2f} u/h",
            (
                maxV_time,
                float(
                    fit_function(maxV_time.total_seconds() / 3600.0, *params)
                ),
            ),
            xytext=(24, 0),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->"},
            ha="left",
            va="center",
        )
        lag_time = kin[K.LAG_TIME]
        if not pd.isna(lag_time) and len(params):
            lag_h = lag_time.total_seconds() / 3600.0
            ax.annotate(
                f"$\\tau_{{lag}}=$ {lag_h:.2f} h",
                (lag_time, float(fit_function(lag_h, *params))),
                xytext=(12, 0),
                textcoords="offset points",
                ha="left",
                va="center",
            )
        # Annotate completion time even if it falls beyond the observed
        # window (clamped to the right edge); the vline above is omitted
        # in that case. Matches legacy plot_kinetics behavior.
        if not pd.isna(ss_time):
            ss_h = ss_time.total_seconds() / 3600.0
            # Same rule as V_max above, and evaluated at the CLAMPED time so the
            # label still lands on the curve when completion falls past the last
            # timepoint. The steady-state hline stays at the reported value,
            # which is drift-free by design -- see the kinetics convention.
            ss_at = min(ss_time, data[x].max())
            ax.annotate(
                f"$\\tau_{{ss}}=$ {ss_h:.2f} h",
                (
                    ss_at,
                    float(
                        fit_function(ss_at.total_seconds() / 3600.0, *params)
                    ),
                ),
                xytext=(0, -12),
                textcoords="offset points",
                ha="left",
                va="top",
            )


def plot_fit_overlay(
    data: pd.DataFrame,
    kinetics: pd.DataFrame,
    *,
    col: str = "Name",
    data_column: str,
    fit_function_name: str,
    x: str = "Time",
    y_label: str | None = None,
    show_data: bool = True,
    show_fit: bool = True,
    annotate: bool = True,
    facet_labels: dict | None = None,
    facet_kws: dict | None = None,
    **kwargs,
) -> sns.FacetGrid:
    """Faceted fit-overlay view (port of legacy plot_kinetics). Facets on `col`
    (default Name). Averages kinetics to (col, Read) granularity so each panel
    carries a single annotated fit.

    facet_labels: optional dict mapping each col value to a custom title string.
    facet_kws: optional dict of kwargs passed to sns.FacetGrid (e.g. {'sharey': False}).
    """
    from cdk.instruments.platereader.constants import PlateReaderDataColumn
    from cdk.analysis.utils.kinetics import average_kinetics

    read = PlateReaderDataColumn.READ
    avg_keys = [col] + ([read] if read in data.columns else [])
    avg = average_kinetics(kinetics, group_by=avg_keys)

    if "row" not in kwargs:
        kwargs.setdefault("col_wrap", min(max(data[col].nunique(), 1), 3))
    if facet_kws is None:
        facet_kws = {}
    g = sns.FacetGrid(
        data, col=col, height=4, aspect=1.5, **kwargs, **facet_kws
    )
    g.map_dataframe(
        _plot_fit_panel,
        kinetics=avg,
        col=col,
        data_column=data_column,
        fit_function_name=fit_function_name,
        x=x,
        show_data=show_data,
        show_fit=show_fit,
        annotate=annotate,
    )
    if facet_labels is not None:
        for col_val, ax in g.axes_dict.items():
            ax.set_title(facet_labels.get(col_val, str(col_val)))
    if y_label:
        g.set_ylabels(y_label)
    if pd.api.types.is_timedelta64_dtype(data.get(x)):
        _format_time_axis(g)
    return g


def _plot_fit_params(kinetics, x, y, hue, ax, palette=None, legend=False):
    """One bar panel: bars per group, dots coloured by fit quality.

    `legend` controls the DOT legend only. The bars' hue is the same column as
    their x, so a bar legend would just repeat the tick labels; the Good Fit
    colours are the only encoding here that cannot be read off an axis, and
    plot_kinetics_summary turns them on for a single panel per row.
    """
    sns.barplot(
        data=kinetics, x=x, y=y, hue=hue, ax=ax, legend=False, palette=palette
    )
    from cdk.instruments.platereader.constants import (
        GOOD_FIT_R_SQUARED,
        KineticOutput as K,
    )

    if K.GOOD_FIT in kinetics.columns:
        sns.stripplot(
            data=kinetics,
            x=x,
            y=y,
            hue=K.GOOD_FIT,
            ax=ax,
            palette={True: "#1f77b4", False: "#ff7f0e"},
            legend=legend,
        )
        if legend and ax.get_legend() is not None:
            ax.legend(
                title=f"Good fit ($R^2$ > {GOOD_FIT_R_SQUARED})",
                loc="best",
                fontsize="x-small",
                title_fontsize="x-small",
            )
    ax.tick_params(axis="x", labelsize="x-small", rotation=90)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(str(y))


def plot_kinetics_summary(
    data: pd.DataFrame,
    kinetics: pd.DataFrame,
    *,
    experiment_split: str = "Name",
    ys_to_plot: list | None = None,
    plot_time_series: bool = True,
    data_column: str,
    fit_function_name: str,
    y_label: str | None = None,
    **kwargs,
) -> "plt.Figure":
    """Per-experiment grid (port of legacy plot_summary): a time-series column
    plus one bar column per kinetic parameter. Faceting on Experiment fires when
    the data carries >1 Experiment value."""
    from cdk.instruments.platereader.constants import KineticOutput as K

    if ys_to_plot is None:
        ys_to_plot = [K.STEADY_STATE, K.MAX_VELOCITY]
        if fit_function_name in {"sigmoid_drift", "sigmoid_drift_offset"}:
            ys_to_plot.append(K.DRIFT)

    experiments = [("Experiment", data)]
    if "Experiment" in data.columns:
        experiments = [
            (e, data[data["Experiment"] == e])
            for e in data["Experiment"].dropna().unique()
        ]

    k = kinetics.reset_index()
    n_rows, n_cols = len(experiments), len(ys_to_plot) + int(plot_time_series)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 5 * n_rows),
        squeeze=False,
        dpi=300,
    )

    user_palette = kwargs.pop("palette", None)
    for i, (experiment, df) in enumerate(experiments):
        ordered_names = list(dict.fromkeys(df[experiment_split].dropna()))
        palette = user_palette or dict(
            zip(ordered_names, sns.color_palette(n_colors=len(ordered_names)))
        )
        if plot_time_series:
            ax = sns.lineplot(
                data=df,
                x="Time",
                y=data_column,
                hue=experiment_split,
                legend=False,
                palette=palette,
                ax=axes[i, 0],
            )
            if pd.api.types.is_timedelta64_dtype(df.get("Time")):
                _format_time_axis(ax)
            if y_label:
                ax.set_ylabel(y_label)
            ax.set_title(str(experiment))
        ksub = k
        if "Experiment" in k.columns and "Experiment" in data.columns:
            ksub = k[k["Experiment"] == experiment]
        bar_axes = list(axes[i, int(plot_time_series) :])
        for j, (ax, y) in enumerate(zip(bar_axes, ys_to_plot)):
            _plot_fit_params(
                ksub,
                x=experiment_split,
                y=y,
                hue=experiment_split,
                ax=ax,
                palette=palette,
                # One key per row, on the last panel, so it sits at the
                # figure's right edge rather than once per parameter.
                legend=(j == len(ys_to_plot) - 1),
            )

    fig.tight_layout()
    return fig


def _format_time_axis(plot: sns.FacetGrid | matplotlib.axes.Axes) -> None:
    """Apply h:mm tick formatting to the x-axis of a timedelta plot.

    Accepts either a FacetGrid (applies to all axes) or a single Axes object.
    Tick labels are formatted as h:mm (e.g. 1:30, 3:00). The x-axis label is
    set to "Time (hours)".
    """
    axes: list[matplotlib.axes.Axes] = (
        list(plot.axes.flatten())
        if isinstance(plot, sns.FacetGrid)
        else [plot]
    )

    for ax in axes:
        ax.xaxis.set_major_locator(
            timple.timedelta.AutoTimedeltaLocator(maxticks=_MAX_TIME_TICKS)
        )
        ax.xaxis.set_major_formatter(
            timple.timedelta.TimedeltaFormatter("%H:%m")
        )
        ax.set_xlabel("Time (hours)")


def _plot_standard_curve_panel(
    data,
    *,
    curve,
    known: str,
    response: str,
    hue: str | None = None,
    show_points: bool = True,
    show_error_bars: bool = True,
    annotate: bool = True,
    palette=None,
    **kwargs,
):
    """One panel: replicate wells, mean +/- SD, the fitted model, the fit
    annotation. Mirrors _plot_fit_panel's role for kinetics."""
    import numpy as np

    from cdk.analysis.utils.fitting import CALIBRATION_MODELS

    ax = plt.gca()
    pts = data[[known, response] + ([hue] if hue else [])].dropna(
        subset=[known, response]
    )
    if pts.empty:
        return

    if show_points:
        sns.scatterplot(
            data=pts,
            x=known,
            y=response,
            hue=hue,
            palette=palette if hue else None,
            color=None if hue else "gray",
            alpha=0.5,
            s=30,
            zorder=1,
            legend=bool(hue),
            ax=ax,
            label=None if hue else "Wells",
        )
    if show_error_bars:
        # Across WELLS, now that each point is already a well: this is the
        # between-well spread, not read noise.
        stats = pts.groupby(known)[response].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            stats[known],
            stats["mean"],
            yerr=stats["std"],
            fmt="o",
            capsize=4,
            color="steelblue",
            markersize=7,
            zorder=2,
            label="Mean +/- SD",
        )

    model = CALIBRATION_MODELS[curve.model]
    x_line = np.linspace(pts[known].min(), pts[known].max(), 100)
    ax.plot(
        x_line,
        model.predict(x_line, curve.result.params),
        "--",
        color="tomato",
        linewidth=1.5,
        zorder=3,
        label="Fit",
    )

    if annotate:
        # Built from the fitted parameter NAMES, so a model that is not a
        # (slope, intercept) pair still annotates.
        terms = ", ".join(
            f"{name} = {value:.4g}"
            for name, value in zip(
                curve.result.param_names, curve.result.params
            )
        )
        ax.text(
            0.05,
            0.95,
            f"{curve.model}: {terms}\n$R^2$ = {curve.result.r_squared:.4f}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )


def plot_standard_curve(
    curve,
    *,
    hue: str | None = None,
    col: str | None = None,
    show_points: bool = True,
    show_error_bars: bool = True,
    annotate: bool = True,
    labels: tuple = (None, None),
    show_plot: bool = False,
    facet_kws: dict | None = None,
    palette=None,
    **kwargs,
) -> sns.FacetGrid:
    """Plot a fitted StandardCurve: one marker per standard well, mean +/- SD
    error bars, the fitted model, and a fit-quality annotation.

    Figure-level and faceted like every other helper here, so it composes the
    same way: `col=` panels, `facet_kws=` reaches FacetGrid, `**kwargs` reaches
    it too, and the return is the FacetGrid.

    Draws `curve.points` -- the collapsed frame the fit actually ran on, one
    row per standard well -- so the markers, the error bars and the line all
    describe the same numbers. Replicate aggregation for the error bars happens
    HERE, never in the fit.
    """
    known = curve.output.name
    response = curve.data_column
    data = curve.points

    if col is not None and "row" not in kwargs:
        kwargs.setdefault("col_wrap", min(max(data[col].nunique(), 1), 3))
    kwargs.setdefault("height", 4)
    kwargs.setdefault("aspect", 1.5)
    g = sns.FacetGrid(data, col=col, **kwargs, **(facet_kws or {}))
    g.map_dataframe(
        _plot_standard_curve_panel,
        curve=curve,
        known=known,
        response=response,
        hue=hue,
        show_points=show_points,
        show_error_bars=show_error_bars,
        annotate=annotate,
        palette=palette,
    )

    x_label, y_label = labels
    g.set_xlabels(x_label or known)
    g.set_ylabels(y_label or curve.source._y_label(response) or response)
    for ax in g.axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=8)
    sns.despine(fig=g.figure)

    if show_plot:
        plt.show()
    return g
