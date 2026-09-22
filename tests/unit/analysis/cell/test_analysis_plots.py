"""Every population plot, with and without a platemap.

What these check is the axis resolution rather than the pixels: given no
platemap a plot has to fall back to ``Well`` and drop its facet dimension,
and given one it has to produce the grid the factors imply. That is the whole
reason these functions moved out of a single-experiment script.
"""


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import QuadMesh

from cdk.analysis.cell import analysis


ALL_PLOTS = [
    "plot_summary",
    "plot_size",
    "plot_intensity",
    "plot_fogplot",
    "plot_fogplot_compare",
    "plot_density_over_time",
    "plot_quantile_ribbon",
    "plot_ecdf",
    "plot_positive_fraction",
    "plot_size_expression",
]

# Panels each plot should draw for a platemap of 2 lipids x 2 osmolarities
# over 3 timepoints.
FACET_PANELS = {
    # row=Lipid x col=Osmolarity, plus the colour bar the panels share. The
    # design has no B-720 well, so one of the four panels has no objects --
    # which is the branch that draws nothing rather than an empty grid.
    "plot_density_over_time": 5,
    "plot_quantile_ribbon": 4,    # row=Lipid x col=Osmolarity
    "plot_ecdf": 6,               # row=Lipid x col=Time
    "plot_positive_fraction": 6,  # row=Metric x col=Lipid
    "plot_summary": 2,            # col=Metric
}


def panel(figure, ylabel):
    """The panel labelled ``ylabel``, which is how plot_summary names them."""
    for ax in figure.axes:
        if ax.get_ylabel() == ylabel:
            return ax
    raise AssertionError(
        f"No {ylabel!r} panel; the figure has "
        f"{[ax.get_ylabel() for ax in figure.axes]}"
    )


@pytest.mark.parametrize("name", ALL_PLOTS)
def test_plot_works_without_a_platemap(measurements, name):
    """Every one of these raised a KeyError on this frame before the move."""
    figure = getattr(analysis, name)(measurements)

    assert isinstance(figure, plt.Figure)
    assert figure.axes
    plt.close(figure)


@pytest.mark.parametrize("name,panels", sorted(FACET_PANELS.items()))
def test_faceted_plot_draws_the_grid_the_factors_imply(faceted, name, panels):
    figure = getattr(analysis, name)(
        faceted, hue="Osmolarity (mM)", facet="Lipid")

    assert len(figure.axes) == panels
    plt.close(figure)


def test_size_expression_facets_by_condition_and_time(faceted):
    figure = analysis.plot_size_expression(faceted, facet="Lipid")

    # 2 lipids x 3 timepoints, plus the colour bar the panels share.
    assert len(figure.axes) == 7
    plt.close(figure)


def test_plots_follow_the_channel_they_are_given(measurements):
    """Nothing may assume GFP is the reporter."""
    figure = analysis.plot_intensity(measurements, channel="Alexa Fluor 647")

    assert figure.axes[0].get_ylabel() == "Intensity Mean (Alexa Fluor 647)"
    plt.close(figure)


def test_ecdf_draws_a_gate_line_for_every_well_in_the_panel(measurements):
    """The gate lines used to assume one well per condition."""
    figure = analysis.plot_ecdf(measurements, timepoints=[0])

    dotted = [line for line in figure.axes[0].lines
              if line.get_linestyle() == ":"]
    assert len(dotted) == 3
    plt.close(figure)


GFP_PANEL = "Median Intensity Mean (GFP)"
MEMBRANE_PANEL = "Median Intensity Mean (Alexa Fluor 647)"
COUNT_PANEL = "Count of Cells"


def test_summary_draws_the_count_and_the_reporter(measurements):
    """The two questions asked of every plate: how many, and how bright."""
    figure = analysis.plot_summary(measurements)

    assert [ax.get_ylabel() for ax in figure.axes] == [COUNT_PANEL, GFP_PANEL]
    plt.close(figure)


@pytest.mark.parametrize("asked", [
    "Alexa Fluor 647",                    # one channel, named bare
    ["Alexa Fluor 647"],                  # the same channel in a list
    "Intensity Mean (Alexa Fluor 647)",   # spelled as the column it is
])
def test_summary_panels_the_channels_it_is_given(measurements, asked):
    """Naming a channel replaces the reporter default rather than adding to
    it -- the segmentation channel is one of these, not a special case."""
    figure = analysis.plot_summary(measurements, channels=asked)

    assert [ax.get_ylabel() for ax in figure.axes] == [
        COUNT_PANEL, MEMBRANE_PANEL]
    plt.close(figure)


def test_summary_panels_channels_in_the_order_asked_for(measurements):
    figure = analysis.plot_summary(
        measurements, channels=["Alexa Fluor 647", "GFP"])

    assert [ax.get_ylabel() for ax in figure.axes] == [
        COUNT_PANEL, MEMBRANE_PANEL, GFP_PANEL]
    plt.close(figure)


def test_summary_panels_a_repeated_channel_once(measurements):
    """A duplicate in the column order seaborn is given draws an empty
    panel, and a caller listing the reporter twice should not see one."""
    figure = analysis.plot_summary(measurements, channels=["GFP", "GFP"])

    assert [ax.get_ylabel() for ax in figure.axes] == [COUNT_PANEL, GFP_PANEL]
    plt.close(figure)


def test_summary_plots_the_median_object_not_the_mean(measurements):
    """These populations have a bright tail that would drag a mean up."""
    well = measurements[measurements["Well"] == "M4"]
    expected = well.groupby("Timepoint")["Intensity Mean (GFP)"].median()

    figure = analysis.plot_summary(measurements)

    traces = [line.get_ydata() for line in panel(figure, GFP_PANEL).lines]
    assert any(np.allclose(trace, expected.to_numpy()) for trace in traces)
    plt.close(figure)


def test_summary_normalises_every_intensity_panel_not_row_order(measurements):
    """Shuffled input must give the same baseline as sorted input."""
    figure = analysis.plot_summary(
        measurements.sample(frac=1, random_state=0),
        channels=["GFP", "Alexa Fluor 647"], normalize=True)

    panels = [ax for ax in figure.axes
              if "relative to its baseline" in ax.get_ylabel()]
    assert len(panels) == 2, "both the reporter and the extra channel"
    for ax in panels:
        starts = [line.get_ydata()[0] for line in ax.lines
                  if len(line.get_ydata()) > 2]
        assert starts, "expected one trace per well"
        assert starts == pytest.approx([1.0] * len(starts))
    plt.close(figure)


def test_summary_leaves_the_count_raw_when_normalising(measurements):
    """A fraction of a baseline count answers a different question."""
    well = measurements[measurements["Well"] == "M4"]
    expected = well.groupby("Timepoint").size()

    figure = analysis.plot_summary(measurements, normalize=True)

    traces = [line.get_ydata() for line in panel(figure, COUNT_PANEL).lines]
    assert any(np.array_equal(trace, expected.to_numpy())
               for trace in traces)
    plt.close(figure)


def test_summary_legend_clears_the_panels(faceted):
    """Laying the grid out again to fit the y labels must not reclaim the
    strip seaborn reserved for the legend, or the key lands on top of the
    last panel's traces.
    """
    figure = analysis.plot_summary(
        faceted, hue="Osmolarity (mM)", facet="Lipid")
    figure.canvas.draw()

    legend, = figure.legends
    box = legend.get_window_extent().transformed(
        figure.transFigure.inverted())
    covered = [ax.get_ylabel() for ax in figure.axes
               if ax.get_position().overlaps(box)]

    assert not covered, f"the legend sits over {covered}"
    plt.close(figure)


CUSTOM_TITLE = "Plate 3 - Mg sweep"

# The plots that caption themselves. The rest are titled only on request, so
# there is no default for a blank title to clear.
TITLED_PLOTS = [
    "plot_density_over_time",
    "plot_quantile_ribbon",
    "plot_ecdf",
    "plot_positive_fraction",
    "plot_size_expression",
    "plot_summary",
]


@pytest.mark.parametrize("name", ALL_PLOTS)
def test_every_plot_takes_a_custom_title(measurements, name):
    """One override spelled the same way everywhere, titled by default or not.

    Retitling from outside resets matplotlib's size and position defaults, so
    the caption has to be settable on the way in.
    """
    figure = getattr(analysis, name)(measurements, title=CUSTOM_TITLE)

    assert figure.get_suptitle() == CUSTOM_TITLE
    plt.close(figure)


@pytest.mark.parametrize("name", TITLED_PLOTS)
def test_a_blank_title_drops_the_default_caption(measurements, name):
    """For a figure going somewhere that carries its own heading."""
    figure = getattr(analysis, name)(measurements, title="")

    assert figure.get_suptitle() == ""
    plt.close(figure)


@pytest.mark.parametrize("name", TITLED_PLOTS)
def test_plots_keep_their_own_title_when_none_is_given(measurements, name):
    """Guards the default captions through the override refactor."""
    figure = getattr(analysis, name)(measurements)

    assert figure.get_suptitle()
    plt.close(figure)


# The fog
# -------
#
# The fogplot is the only view here that accounts for every object rather
# than an aggregate of them, which is what makes it the one place a second
# population shows up as itself: a gap between two bands, a tail splitting
# off, a handful of bright outliers. Those readings are what these guard.
#


FOGPLOTS = ["plot_fogplot", "plot_fogplot_compare"]


def panels(figure):
    """The plot axes, skipping the colourbar's own."""
    return [ax for ax in figure.axes if ax.get_label() != "<colorbar>"]


def fog_offsets(figure):
    """Every plotted point in the figure, as one (n, 2) array."""
    return np.vstack([
        collection.get_offsets()
        for ax in figure.axes
        for collection in ax.collections
        if len(collection.get_offsets())
    ])


@pytest.mark.parametrize("name", FOGPLOTS)
def test_fogplot_draws_every_object(measurements, name):
    """A sparse bright fringe is three objects; drawing all but a few of
    them is losing the reading."""
    figure = getattr(analysis, name)(measurements)

    assert len(fog_offsets(figure)) == len(measurements)
    plt.close(figure)


@pytest.mark.parametrize("name", FOGPLOTS)
def test_fogplot_draws_a_frame_of_any_size(measurements, name):
    """Marks are jittered and drawn over one another rather than packed
    against their neighbours, so a crowded slot costs no more than a sparse
    one. What size decides is which reading you get, not whether the figure
    comes back."""
    crowded = pd.concat([measurements] * 30, ignore_index=True)

    figure = getattr(analysis, name)(crowded)

    assert len(fog_offsets(figure)) == len(crowded)
    plt.close(figure)


# Density over time
# -----------------
#
# The fog at the size a real frame arrives in. Objects are binned rather than
# placed, so it costs the same however many there are, and each timepoint is
# normalised to its own object count -- which is the whole reason it is not
# just a fogplot with wider marks. Object counts drift over a run, as objects
# leave the frame and the segmentation changes its mind, and against raw
# counts "more objects were found at this timepoint" and "the population
# moved" are the same picture.


def density_meshes(figure):
    """The binned panels, skipping the colourbar's own mesh."""
    return [mesh for ax in panels(figure)
            for mesh in ax.collections if isinstance(mesh, QuadMesh)]


def test_density_logs_the_value_axis(measurements):
    """Brightness carries a tail, and two modes separated in log space land
    in the bottom sliver of a linear axis. Every other distribution view
    here logs by default; this one used not to."""
    figure = analysis.plot_density_over_time(measurements)

    assert all(ax.get_yscale() == "log" for ax in panels(figure))
    plt.close(figure)


def test_density_takes_a_linear_axis_when_asked(measurements):
    """A bounded measure needs one -- Eccentricity is 0 for a circle, and a
    log axis both squashes its range and drops the objects sitting at 0."""
    figure = analysis.plot_density_over_time(measurements, logy=False)

    assert all(ax.get_yscale() == "linear" for ax in panels(figure))
    plt.close(figure)


def test_density_normalises_each_timepoint_to_its_own_count(faceted):
    """A timepoint that found twice as many objects is not twice as dense
    everywhere. Every column is a fraction of the objects in that column, so
    it sums to one wherever the timepoint found anything at all."""
    bins = 24
    figure = analysis.plot_density_over_time(faceted, bins=bins)

    shape = (bins, faceted["Timepoint"].nunique())

    for mesh in density_meshes(figure):
        grid = np.ma.filled(mesh.get_array(), 0).reshape(shape)
        totals = grid.sum(axis=0)
        assert np.allclose(totals[totals > 0], 1.0)
    plt.close(figure)


def test_density_spans_every_object(measurements):
    """No trimming. The brightest objects in this data sit at the sensor's
    own ceiling, and an axis that stops below them hides that the camera
    clipped rather than that the population did."""
    figure = analysis.plot_density_over_time(measurements)
    value = measurements[analysis.intensity_column(measurements)]

    for ax in panels(figure):
        low, high = ax.get_ylim()
        assert low <= value.min() and high >= value.max()
    plt.close(figure)


def test_density_shares_one_colour_scale_across_panels(faceted):
    """Shared axes invite reading one panel against the next, which a
    per-panel scale would quietly break -- the emptiest condition would be
    painted exactly like the fullest."""
    figure = analysis.plot_density_over_time(faceted, hue="Name")

    meshes = density_meshes(figure)

    assert len(meshes) > 1, "one panel cannot show a shared scale"
    assert len({(m.norm.vmin, m.norm.vmax) for m in meshes}) == 1
    plt.close(figure)


def test_density_is_reproducible(measurements):
    """Bin edges are a function of the data, not of a random draw."""
    first = analysis.plot_density_over_time(measurements)
    second = analysis.plot_density_over_time(measurements)

    assert np.array_equal(
        np.ma.filled(density_meshes(first)[0].get_array(), 0),
        np.ma.filled(density_meshes(second)[0].get_array(), 0),
    )
    plt.close(first)
    plt.close(second)


def test_density_ticks_the_timepoints_not_the_gaps_between_them(measurements):
    """A column is an acquisition, so the tick under it has to be one. Left
    to itself matplotlib ticks whatever round numbers fall in range -- ten
    timepoints come out labelled 0.0, 2.5, 5.0, 7.5, naming two acquisitions
    that never happened."""
    # Three timepoints get ticked 0, 1, 2 whatever happens, so the run has to
    # be long enough for matplotlib to prefer round numbers over real ones.
    run = pd.concat(
        [measurements.assign(Timepoint=t) for t in range(10)],
        ignore_index=True,
    )
    figure = analysis.plot_density_over_time(run)
    timepoints = set(run["Timepoint"].unique())

    for ax in panels(figure):
        low, high = ax.get_xlim()
        shown = {t for t in ax.get_xticks() if low <= t <= high}
        assert shown, "no timepoint is labelled at all"
        assert shown <= timepoints, f"{shown - timepoints} are not timepoints"
    plt.close(figure)
