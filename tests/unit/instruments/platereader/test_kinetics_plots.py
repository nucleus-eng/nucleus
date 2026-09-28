import matplotlib

matplotlib.use("Agg")

import matplotlib.figure
import pytest
import seaborn as sns


def test_plot_scatter_returns_facetgrid():
    import pandas as pd
    from cdk.viz import plotting

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
    g = plotting.plot_scatter(df, x="x", y="y")
    assert isinstance(g, sns.FacetGrid)


def test_plot_fit_overlay_returns_facetgrid(kinetic_data):
    from cdk.viz import plotting

    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    g = plotting.plot_fit_overlay(
        kinetic_data.data,
        kin.results,
        col="Name",
        data_column=kin.data_column,
        fit_function_name=kin.fit_function,
    )
    assert isinstance(g, sns.FacetGrid)


def test_plot_kinetics_summary_returns_figure(kinetic_data):
    from cdk.viz import plotting

    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    fig = plotting.plot_kinetics_summary(
        kinetic_data.data,
        kin.results,
        data_column=kin.data_column,
        fit_function_name=kin.fit_function,
    )
    assert isinstance(fig, matplotlib.figure.Figure)


def test_kinetics_plot_data_returns_curves(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    assert isinstance(kin.plot_data(), sns.FacetGrid)


def test_kinetics_plot_returns_fit_overlay_facetgrid(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    g = kin.plot()
    assert isinstance(g, sns.FacetGrid)  # primary view = fit overlay
    # The fit overlay always draws a raw-data scatter; plain curves would not.
    assert any(ax.collections for ax in g.axes.flatten())


def test_kinetics_plot_summary_returns_figure(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    assert isinstance(kin.plot_summary(), matplotlib.figure.Figure)


def test_kinetics_plot_response_scatter_for_numeric_x(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    g = kin.plot_response("[DNA] (ng/uL)", "Steady State")
    assert isinstance(g, sns.FacetGrid)
    assert g.axes.flatten()[0].collections  # scatter draws PathCollections


def test_kinetics_plot_response_bar_for_categorical_x(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    g = kin.plot_response("Name", "Steady State")
    assert isinstance(g, sns.FacetGrid)
    assert g.axes.flatten()[0].patches  # bars draw Rectangles


def test_kinetics_plot_response_kind_override(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    g = kin.plot_response("Name", "Steady State", kind="scatter")
    assert g.axes.flatten()[0].collections


def test_kinetics_plot_response_rejects_bad_kind(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    with pytest.raises(ValueError):
        kin.plot_response("Name", "Steady State", kind="line")


def test_plot_kinetics_summary_handles_data_without_experiment(kinetic_data):
    from cdk.viz import plotting

    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    # results has no Experiment level here; force the mismatch the bug needed:
    results = kin.results.copy()
    results["Experiment"] = "real-exp-name"  # value != literal "Experiment"
    data_no_exp = kinetic_data.data.drop(
        columns=["Experiment"], errors="ignore"
    )

    fig = plotting.plot_kinetics_summary(
        data_no_exp,
        results.set_index("Experiment", append=True),
        data_column=kin.data_column,
        fit_function_name=kin.fit_function,
    )
    import matplotlib.figure

    assert isinstance(fig, matplotlib.figure.Figure)
    # The bar panel(s) must contain drawn bars (patches), proving ksub was not
    # silently filtered to empty.
    bar_axes = [ax for ax in fig.axes if ax.patches]
    assert bar_axes, "expected at least one bar panel with drawn bars"


# --- plot_summary: exclude_types -------------------------------------------


def _summary_axes(fig, n_bar_panels):
    """(time-series axes, bar axes) for a single-experiment summary figure."""
    axes = fig.axes
    return axes[0], axes[1 : 1 + n_bar_panels]


def test_plot_summary_excludes_standards_and_blanks_by_default(kinetic_data):
    """The bars come from `results`, which kinetic_analysis already stripped of
    standards and blanks; the curves must describe the same wells.

    Counted, not read off labels: the time-series lineplot is drawn with
    legend=False, so its lines carry no usable labels and any label-based
    assertion here passes vacuously.
    """
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    fig = kin.plot_summary()

    kept = kinetic_data.data[
        ~kinetic_data.data["Type"].isin(["Standard", "Blank"])
    ]["Name"].nunique()
    assert kept < kinetic_data.data["Name"].nunique(), "nothing to exclude"

    assert len(fig.axes[0].get_lines()) == kept


def test_plot_summary_panels_agree_with_the_bars(kinetic_data):
    """The invariant the default exists to hold: every group drawn in the
    time-series panel has a row in the fit results, and vice versa."""
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    fig = kin.plot_summary()

    n_curves = len(fig.axes[0].get_lines())
    n_bars = kin.results.reset_index()["Name"].nunique()
    assert n_curves == n_bars


def test_plot_summary_exclude_types_none_keeps_everything(kinetic_data):
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])

    default = kin.plot_summary()
    everything = kin.plot_summary(exclude_types=None)

    n_default = len(default.axes[0].get_lines())
    n_all = len(everything.axes[0].get_lines())
    assert n_all > n_default


def test_plot_summary_without_a_type_column_does_not_raise(kinetic_data):
    """A block with no platemap merged has no Type; the filter must no-op."""
    import dataclasses

    bare = dataclasses.replace(
        kinetic_data, data=kinetic_data.data.drop(columns=["Type"])
    )
    kin = bare.fit_kinetics(group_by=["Name", "Read", "Well"])

    assert isinstance(kin.plot_summary(), matplotlib.figure.Figure)


# --- plot_summary: the Good Fit legend -------------------------------------


def _legend_axes(fig):
    return [ax for ax in fig.axes if ax.get_legend() is not None]


def test_plot_summary_shows_the_good_fit_legend_once(kinetic_data):
    """Exactly one panel carries the key -- not every bar panel, which is the
    obvious wrong fix, and not none, which is the bug."""
    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    fig = kin.plot_summary()

    with_legend = _legend_axes(fig)
    assert len(with_legend) == 1
    # ...and it is the last bar panel, so the key sits at the right edge.
    assert with_legend[0] is fig.axes[-1]


def test_good_fit_legend_names_the_r_squared_threshold(kinetic_data):
    from cdk.instruments.platereader.constants import GOOD_FIT_R_SQUARED

    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    fig = kin.plot_summary()

    title = _legend_axes(fig)[0].get_legend().get_title().get_text()
    assert str(GOOD_FIT_R_SQUARED) in title


def test_no_good_fit_legend_without_the_column(kinetic_data):
    from cdk.instruments.platereader.constants import KineticOutput as K
    from cdk.viz import plotting

    kin = kinetic_data.fit_kinetics(group_by=["Name", "Read", "Well"])
    results = kin.results.drop(columns=[K.GOOD_FIT])

    fig = plotting.plot_kinetics_summary(
        kin.source.data,
        results,
        data_column=kin.data_column,
        fit_function_name=kin.fit_function,
    )

    assert _legend_axes(fig) == []


# --- fit-overlay annotations land on the curve ------------------------------

# Planted sigmoid_drift_offset: a real drift and a real offset, so the terms
# the old anchors dropped are both non-zero and distinguishable.
_L, _K, _T0, _B, _TAU, _C = 10.0, 1.5, 6.0, 0.30, 0.0, 4.0


def _drift_offset_block(L=_L, k=_K, t0=_T0, b=_B, tau=_TAU, c=_C):
    import numpy as np
    import pandas as pd
    from cdk.analysis.utils.fitting import FIT_FUNCTIONS
    from cdk.instruments.platereader import (
        PlateReaderData,
        PlateReaderDataFormat,
    )
    from cdk.instruments.platereader.constants import (
        PlateReaderDataColumn as C_,
    )

    f = FIT_FUNCTIONS["sigmoid_drift_offset"]
    hours = np.arange(0, 12.25, 0.25)
    rows = [
        {
            C_.WELL: well,
            C_.READ: "GFP",
            "Name": "S1",
            "Type": "Sample",
            C_.TIME: pd.to_timedelta(h, unit="h"),
            C_.DATA: float(f(h, L, k, t0, b, tau, c)),
        }
        for well in ("A1",)
        for h in hours
    ]
    return PlateReaderData(
        data=pd.DataFrame(rows),
        platemap_columns={"Name", "Type"},
        metadata_columns={C_.READ},
        format=PlateReaderDataFormat.KINETIC,
    )


def _annotation(ax, prefix):
    for t in ax.texts:
        if t.get_text().startswith(prefix):
            return t
    raise AssertionError(
        f"no annotation starting {prefix!r} in {[t.get_text() for t in ax.texts]}"
    )


def _fit_at(kin, hours):
    from cdk.analysis.utils.fitting import FIT_FUNCTIONS
    from cdk.instruments.platereader.constants import KineticOutput as K

    params = kin.results.reset_index().iloc[0][K.FIT_PARAMS]
    return float(FIT_FUNCTIONS[kin.fit_function](hours, *params)), params


def test_vmax_arrow_lands_on_the_curve():
    """It used to anchor at the bare sigmoid midpoint L/2, dropping the offset
    and the drift, so the arrow pointed beside the tangent it labels."""
    from cdk.instruments.platereader.constants import KineticOutput as K

    kin = _drift_offset_block().fit_kinetics(
        fit_function_name="sigmoid_drift_offset",
        group_by=["Name", "Read", "Well"],
    )
    g = kin.plot(exclude_types=None)
    ax = g.axes.flat[0]

    row = kin.results.reset_index().iloc[0]
    t0_h = row[K.MAX_VELOCITY_TIME].total_seconds() / 3600.0
    on_curve, params = _fit_at(kin, t0_h)

    y = _annotation(ax, "$V_{max}").xy[1]
    assert y == pytest.approx(on_curve, rel=1e-6)
    # ...and the old anchor is materially different, so this cannot pass by luck.
    assert abs(on_curve - params[0] / 2.0) > 1.0


def test_tau_ss_label_lands_on_the_curve():
    from cdk.instruments.platereader.constants import KineticOutput as K

    kin = _drift_offset_block().fit_kinetics(
        fit_function_name="sigmoid_drift_offset",
        group_by=["Name", "Read", "Well"],
    )
    g = kin.plot(exclude_types=None)
    ax = g.axes.flat[0]

    row = kin.results.reset_index().iloc[0]
    last = kin.source.data["Time"].max()
    ss_at = min(row[K.COMPLETION_TIME], last)
    on_curve, _ = _fit_at(kin, ss_at.total_seconds() / 3600.0)

    y = _annotation(ax, "$\\tau_{ss}").xy[1]
    assert y == pytest.approx(on_curve, rel=1e-6)
    assert y != pytest.approx(row[K.STEADY_STATE], rel=1e-6)


def test_annotations_are_unchanged_for_a_plain_sigmoid():
    """With no drift and no offset the old and new anchors coincide, so the
    fix is a no-op exactly where there is nothing to correct."""
    from cdk.instruments.platereader.constants import KineticOutput as K

    kin = _drift_offset_block(b=0.0, c=0.0).fit_kinetics(
        fit_function_name="sigmoid_drift_offset",
        group_by=["Name", "Read", "Well"],
    )
    g = kin.plot(exclude_types=None)

    row = kin.results.reset_index().iloc[0]
    y = _annotation(g.axes.flat[0], "$V_{max}").xy[1]
    assert y == pytest.approx(row[K.FIT_PARAMS][0] / 2.0, rel=1e-6)


@pytest.fixture(autouse=True)
def _close_figures():
    """These tests render many figures; close them so pyplot does not warn."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
