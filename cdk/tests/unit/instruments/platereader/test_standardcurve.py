import dataclasses

import numpy as np
import pandas as pd

from cdk.instruments.platereader import PlateReaderData, PlateReaderDataFormat
from cdk.instruments.platereader.constants import PlateReaderDataColumn
from cdk.instruments.platereader.lineage import Quantity, Transform
from cdk.instruments.platereader.standardcurve import StandardCurve

WELL = PlateReaderDataColumn.WELL
READ = PlateReaderDataColumn.READ
DATA_RATIO = PlateReaderDataColumn.DATA_RATIO
NAME = "Name"


def _ratio_block():
    # ratio = 0.8*pH - 2.0 over standard wells named "BCECF standard".
    rows = []
    for well, pH in [("G3", 6.0), ("G4", 6.5), ("G5", 7.0), ("G6", 7.5)]:
        rows.append(
            {
                WELL: well,
                READ: "490,535 / 440,535",
                NAME: "BCECF standard",
                "pH": pH,
                DATA_RATIO: 0.8 * pH - 2.0,
            }
        )
    df = pd.DataFrame(rows)
    # Mimic a block whose active column is the ratio (role Quantity("Ratio")).
    entry = Transform(
        kind="ratio",
        source_columns=(PlateReaderDataColumn.DATA,),
        output_column=DATA_RATIO,
        output_role=Quantity("Ratio"),
        params={},
    )
    return PlateReaderData(
        data=df,
        platemap_columns={NAME, "pH"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
        lineage=(entry,),
    )


def test_fit_recovers_calibration():
    block = _ratio_block()
    curve = StandardCurve.fit(block, known="pH")
    np.testing.assert_allclose(curve.result.params, [0.8, -2.0], atol=1e-9)
    assert curve.expects == Quantity("Ratio")
    assert curve.output == Quantity("pH")


def test_apply_inverts_to_pH():
    curve = StandardCurve.fit(_ratio_block(), known="pH")
    ratios = pd.Series([0.8 * 7.0 - 2.0])
    out = curve.apply(ratios)
    np.testing.assert_allclose(out.to_numpy(), [7.0], atol=1e-9)


import pytest  # noqa: E402

from cdk.instruments.platereader.lineage import Measurement  # noqa: E402,F401


def _sample_ratio_block():
    # A sample block at ratio stage (role Quantity("Ratio")), no pH column.
    rows = [
        {
            WELL: "C4",
            READ: "490,535 / 440,535",
            NAME: "Cytosol 1",
            DATA_RATIO: 0.8 * 7.0 - 2.0,
        }
    ]
    df = pd.DataFrame(rows)
    entry = Transform(
        kind="ratio",
        source_columns=(PlateReaderDataColumn.DATA,),
        output_column=DATA_RATIO,
        output_role=Quantity("Ratio"),
        params={},
    )
    return PlateReaderData(
        data=df,
        platemap_columns={NAME},
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
        lineage=(entry,),
    )


def test_fit_standard_curve_method_delegates():
    curve = _ratio_block().fit_standard_curve(known="pH")
    np.testing.assert_allclose(curve.result.params, [0.8, -2.0], atol=1e-9)


def test_standardize_writes_data_standardized():
    curve = _ratio_block().fit_standard_curve(known="pH")
    out = _sample_ratio_block().standardize(curve)
    col = PlateReaderDataColumn.DATA_STANDARDIZED
    assert out.active_data_column == col
    np.testing.assert_allclose(out.data[col].to_numpy(), [7.0], atol=1e-9)
    assert "pH" not in out.data.columns
    assert out.lineage[-1].kind == "standardize"
    assert out.lineage[-1].output_role == Quantity("pH")


def test_standardize_labels_the_axis_after_known_by_default():
    curve = _ratio_block().fit_standard_curve(known="pH")
    out = _sample_ratio_block().standardize(curve)

    assert out._y_label(out.active_data_column) == "Estimated pH"


def test_standardize_takes_an_axis_label():
    curve = _ratio_block().fit_standard_curve(known="pH")
    out = _sample_ratio_block().standardize(curve, label="Cytosolic pH")

    assert out._y_label(out.active_data_column) == "Cytosolic pH"
    assert out.lineage[-1].params["label"] == "Cytosolic pH"


def test_standardize_raises_on_role_mismatch():
    curve = _ratio_block().fit_standard_curve(known="pH")
    # A RAW block (active role Measurement.RAW) must not be standardized
    # against a curve that expects Quantity("Ratio").
    raw = pd.DataFrame(
        [{WELL: "C4", READ: "x", PlateReaderDataColumn.DATA: 1.0}]
    )
    raw_block = PlateReaderData(
        data=raw,
        platemap_columns=set(),
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
    )
    with pytest.raises(TypeError, match="expects"):
        raw_block.standardize(curve)


import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def test_standard_curve_plot_returns_facet_grid():
    """Figure-level, like every other helper in viz.plotting -- so it
    facets and composes the same way."""
    import seaborn as sns

    curve = _ratio_block().fit_standard_curve(known="pH")
    g = curve.plot()
    assert isinstance(g, sns.FacetGrid)
    plt.close("all")


def test_summary_tabulates_parameters_and_r_squared():
    """print(curve.result) is the quick look; summary() is the tabular one
    a notebook can render."""
    import pandas as pd

    curve = StandardCurve.fit(_ratio_block(), known="pH")

    summary = curve.summary()

    assert isinstance(summary, pd.DataFrame)
    assert list(summary.columns) == ["value"]
    assert "r_squared" in summary.index
    # Every fitted parameter is named, not positional.
    for name in curve.result.param_names:
        assert name in summary.index
    assert summary.loc["r_squared", "value"] == curve.result.r_squared


# --- plot contract: the conventions shared with the other viz helpers -----


def _curve():
    return _ratio_block().fit_standard_curve(known="pH")


def test_plot_labels_axes_from_the_fit_by_default():
    """x is the known quantity, y comes from the lineage role of the fitted
    column -- the same _y_label the other plot methods use."""
    g = _curve().plot()

    ax = g.axes.flat[0]
    assert ax.get_xlabel() == "pH"
    assert ax.get_ylabel() == "Estimated Ratio"
    plt.close("all")


def test_plot_labels_can_be_overridden():
    g = _curve().plot(labels=("Buffer pH", "490/440"))

    ax = g.axes.flat[0]
    assert ax.get_xlabel() == "Buffer pH"
    assert ax.get_ylabel() == "490/440"
    plt.close("all")


def test_plot_forwards_kwargs_to_the_facet_grid():
    """The old signature accepted **kwargs and dropped them on the floor, so
    curve.plot(height=...) silently did nothing."""
    # Deliberately NOT seaborn's defaults (height=3, aspect=1) -- with those
    # the assertion passes even when the kwargs are dropped on the floor.
    g = _curve().plot(height=2.5, aspect=2.0)

    assert g.figure.get_figheight() == pytest.approx(2.5)
    assert g.figure.get_figwidth() == pytest.approx(5.0)
    plt.close("all")


def test_plot_rejects_unknown_kwargs():
    """Silently ignoring them is what hid the bug above."""
    with pytest.raises(TypeError):
        _curve().plot(not_a_real_kwarg=1)
    plt.close("all")


def test_plot_facets_on_a_column():
    g = _curve().plot(col=WELL)

    assert len(g.axes.flat) == 4
    plt.close("all")


def test_plot_show_plot_calls_show(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))

    _curve().plot(show_plot=True)

    assert calls == [1]
    plt.close("all")


def test_plot_annotates_a_model_that_is_not_a_slope_intercept_pair():
    """The annotation is built from the fitted parameter NAMES, so the next
    model in the registry does not make it raise on unpacking."""
    from cdk.analysis.utils.fitting import (
        CALIBRATION_MODELS,
        CalibrationModel,
        FitResult,
    )

    class _ThreeParam(CalibrationModel):
        param_names = ["a", "b", "c"]

        def fit(self, x, y):
            return FitResult(
                function_name="three_param",
                params=np.array([1.5, 2.5, 3.5]),
                param_names=list(self.param_names),
                r_squared=0.99,
                success=True,
            )

        def predict(self, x, params):
            return params[0] * np.asarray(x, dtype=float) + params[1]

        def invert(self, y, params):
            return (np.asarray(y, dtype=float) - params[1]) / params[0]

    CALIBRATION_MODELS["three_param"] = _ThreeParam()
    try:
        curve = _ratio_block().fit_standard_curve(
            known="pH",
            model="three_param",
        )
        g = curve.plot()
    finally:
        del CALIBRATION_MODELS["three_param"]

    text = " ".join(t.get_text() for t in g.axes.flat[0].texts)
    assert "a = 1.5" in text and "b = 2.5" in text and "c = 3.5" in text
    plt.close("all")


def test_plot_draws_the_column_that_was_fit_not_the_active_one():
    """The old plot read source.active_data_column, so an explicit
    data_column= drew one column with the other's line over it."""
    block = _ratio_block()
    raw = block.data.assign(
        **{PlateReaderDataColumn.DATA: block.data["pH"] * 3.0 - 1.0}
    )
    block = PlateReaderData(
        data=raw,
        platemap_columns={NAME, "pH"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
        lineage=block.lineage,
    )
    assert block.active_data_column == DATA_RATIO

    curve = block.fit_standard_curve(
        known="pH",
        data_column=PlateReaderDataColumn.DATA,
    )

    assert curve.data_column == PlateReaderDataColumn.DATA
    # The raw column's planted line, not the ratio's (0.8, -2.0).
    np.testing.assert_allclose(curve.result.params, [3.0, -1.0], atol=1e-9)

    g = curve.plot()
    drawn = g.axes.flat[0].collections[0].get_offsets()
    np.testing.assert_allclose(
        sorted(drawn[:, 1]),
        sorted(curve.points[PlateReaderDataColumn.DATA]),
        atol=1e-9,
    )
    plt.close("all")


# --- the known column picks the wells ------------------------------------


DATA = PlateReaderDataColumn.DATA
TYPE = "Type"


def _plate(curve_names):
    """A raw endpoint plate: a four-point curve (Data = 3*conc + 1), a
    single-point Standard with no known value, and two samples.

    ``curve_names`` maps each concentration to the Name its wells carry.
    """
    rows = [
        {WELL: well, NAME: curve_names(conc), TYPE: "Standard", "conc": conc}
        for well, conc in [("H1", 0.0), ("H2", 0.5), ("H3", 1.0), ("H4", 2.0)]
    ]
    rows += [
        {WELL: "K1", NAME: "1 uM Standard", TYPE: "Standard"},
        {WELL: "A1", NAME: "S1", TYPE: "Sample"},
        {WELL: "A2", NAME: "S2", TYPE: "Sample"},
    ]
    df = pd.DataFrame(rows)
    df[READ] = "GFP"
    df[DATA] = (3.0 * df["conc"] + 1.0).fillna(10.0)
    return PlateReaderData(
        data=df,
        platemap_columns={NAME, TYPE, "conc"},
        metadata_columns={READ},
        format=PlateReaderDataFormat.ENDPOINT,
    )


def _per_concentration(conc):
    return f"Std {conc} uM"


def test_known_is_the_first_positional_argument():
    curve = _plate(_per_concentration).fit_standard_curve("conc")

    np.testing.assert_allclose(curve.result.params, [3.0, 1.0], atol=1e-9)


def test_fits_every_row_with_a_known_value_and_nothing_else():
    """The single-point standard and the samples have no known value, so
    they stay out -- whatever they are named or typed."""
    curve = _plate(_per_concentration).fit_standard_curve("conc")

    assert sorted(curve.points[WELL]) == ["H1", "H2", "H3", "H4"]
    assert curve.result.r_squared == 1.0


def test_names_do_not_change_the_fit():
    """One Name per concentration fits the same line as one shared Name."""
    own = _plate(_per_concentration).fit_standard_curve("conc")
    shared = _plate(lambda conc: "Std curve").fit_standard_curve("conc")

    np.testing.assert_allclose(own.result.params, shared.result.params)


def test_points_keep_each_wells_own_name():
    curve = _plate(_per_concentration).fit_standard_curve("conc")

    by_well = curve.points.set_index(WELL)[NAME].to_dict()
    assert by_well == {
        "H1": "Std 0.0 uM",
        "H2": "Std 0.5 uM",
        "H3": "Std 1.0 uM",
        "H4": "Std 2.0 uM",
    }


def test_a_curve_and_a_normalize_standard_share_a_plate():
    plate = _plate(_per_concentration)

    plate.fit_standard_curve("conc")
    normalized = plate.normalize("1 uM Standard")

    sample = normalized.data.set_index(WELL).loc["A1"]
    assert sample[PlateReaderDataColumn.DATA_NORMALIZED] == 1.0


def test_missing_known_column_names_it():
    with pytest.raises(ValueError, match="No 'nope' column to read known"):
        _plate(_per_concentration).fit_standard_curve("nope")


def test_empty_known_column_says_to_fill_it_in():
    plate = _plate(_per_concentration)
    empty = dataclasses.replace(plate, data=plate.data.assign(conc=np.nan))

    with pytest.raises(ValueError, match="has no values; fill it in"):
        empty.fit_standard_curve("conc")


def test_standard_name_is_no_longer_accepted():
    """Loud rather than silently ignored: the old argument would otherwise
    vanish into the window keywords."""
    with pytest.raises(TypeError, match="standard_name"):
        _plate(_per_concentration).fit_standard_curve(
            "conc", standard_name="Std curve"
        )


def _with_unread(plate, wells):
    """The same plate with ``wells`` read as over range (NaN)."""
    data = plate.data.copy()
    data.loc[data[WELL].isin(wells), DATA] = np.nan
    return dataclasses.replace(plate, data=data)


def test_wells_with_no_readings_are_named_and_left_out(caplog):
    plate = _with_unread(_plate(_per_concentration), ["H4"])

    with caplog.at_level(
        "WARNING", logger="cdk.instruments.platereader.standardcurve"
    ):
        curve = plate.fit_standard_curve("conc")

    assert any(
        "H4 have no readings" in r.message and "left out" in r.message
        for r in caplog.records
    )
    assert sorted(curve.points[WELL]) == ["H1", "H2", "H3"]
    np.testing.assert_allclose(curve.result.params, [3.0, 1.0], atol=1e-9)


def test_too_few_read_concentrations_raise():
    """Leaving the unread wells out must not quietly fit one level."""
    plate = _with_unread(_plate(_per_concentration), ["H2", "H3", "H4"])

    with pytest.raises(ValueError, match="a curve needs two"):
        plate.fit_standard_curve("conc")


def test_standards_across_reads_raise_and_name_the_fix():
    """One curve per read: a line through two gains describes neither."""
    plate = _plate(_per_concentration)
    other = plate.data.assign(**{READ: "GFP-high", DATA: plate.data[DATA] * 5})
    both = dataclasses.replace(
        plate, data=pd.concat([plate.data, other], ignore_index=True)
    )

    with pytest.raises(
        ValueError, match=r"span 2 reads .*select\(read=\.\.\.\)"
    ):
        both.fit_standard_curve("conc")

    one = both.select(read="GFP").fit_standard_curve("conc")
    np.testing.assert_allclose(one.result.params, [3.0, 1.0], atol=1e-9)


def test_standardize_leaves_other_reads_nan_and_warns(caplog):
    plate = _plate(_per_concentration)
    other = plate.data.assign(**{READ: "GFP-high", DATA: plate.data[DATA] * 5})
    both = dataclasses.replace(
        plate, data=pd.concat([plate.data, other], ignore_index=True)
    )
    curve = both.select(read="GFP").fit_standard_curve("conc")

    with caplog.at_level("WARNING", logger="cdk.instruments.platereader.data"):
        out = both.standardize(curve).data

    converted = out.groupby(READ)[
        PlateReaderDataColumn.DATA_STANDARDIZED
    ].apply(lambda s: s.notna().sum())
    assert converted["GFP-high"] == 0
    assert converted["GFP"] == len(plate.data)
    assert any("not fit on (GFP-high)" in r.message for r in caplog.records)


def test_standardize_leaves_the_known_column_alone():
    """The known column is the platemap's record of which wells are
    standards, so a standardized block refits on the same wells."""
    plate = _plate(_per_concentration)
    out = plate.standardize(plate.fit_standard_curve("conc"))

    pd.testing.assert_series_equal(out.data["conc"], plate.data["conc"])
    refit = out.fit_standard_curve("conc", data_column=DATA)
    assert sorted(refit.points[WELL]) == ["H1", "H2", "H3", "H4"]
