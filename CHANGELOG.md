# Changelog

Notable changes to the `cdk` package, for the people whose notebooks import it.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
**Breaking** marks a change that can make existing code fail or read
differently; each one says what to do about it.

## Scope

This file starts on 2026-09-21 and is not retrospective. `[Unreleased]` below
covers the plate-reader object-API work on `feat/new-standards` — everything
that branch carries beyond `main`. It is **not** a complete record of
everything unreleased: `main` itself is ~262 commits past the last tag
(`v0.5.2`, 2026-02-02), and that history was not backfilled. For anything
older, `git log` and the design notes in `guidance/design/implemented/` are the
record.

## [Unreleased]

### Added

- `PlateReaderData.standardize(curve, label=...)` — the axis label plots use
  for the standardized column; defaults to `"Estimated <known>"`.

- `PlateReaderData.fit_standard_curve(..., window_start=, window_end=)` — read
  the curve off a chosen stretch of the run, with the same bound convention as
  `blank()` and `normalize()`.
- `StandardCurve` now carries the fit's provenance: `.points` (the collapsed
  frame actually fit, one row per standard well), `.data_column` (the column
  fit, which need not be the block's active one) and `.window` (the resolved
  bounds, not `"auto"`).
- `PlateReaderData.compute_reference_values(name, ...)` — the reference itself,
  as a Series indexed by its match key, with the defaults `.blank()` and
  `.normalize()` use. Lets you see what a standard read before dividing by it.
- `PlateReaderData.select_time(window_start=, window_end=, per_well=False)` —
  time-window selection without dropping to pandas. Chains with `.select()`.
- `.blank()` and `.normalize()` gain `per_timepoint`, `group_by`,
  `window_start` and `window_end`. `per_timepoint=True` matches the reference
  timepoint by timepoint, which is the remedy for a drifting blank.
- `StandardCurve.summary()` — fit parameters and R² as a frame.
- `analysis.cytosol.reference`: `window_mask`, `select_window`,
  `compute_window_means`, `compute_reference_values`, `combine_with_reference`
  as public primitives over plain DataFrames.
- `analysis.utils.fitting.fit_standard_curve` and
  `analysis.utils.kinetics` — standard-curve and kinetic fitting over any
  frame, reusable outside the plate reader (microscopy, other time series).
- `constants`: `ID_COLUMNS` (the columns identifying one measurement series),
  `x_column` (what a frame varies along), `spectrum_columns`.
- `PlateReaderData.create` now detects spectrum data instead of warning "if
  this is a spectrum, please specify `format='spectrum'`".

### Changed

- **Breaking — modules moved.** `analysis/cytosol/analysis.py` is split into
  `cytosol/reference.py`, `cytosol/plotting.py` and `utils/kinetics.py`, with
  no shim: update imports. `instruments/platereader/transforms.py` is retired,
  its ratio moving to `analysis/cytosol/ratio.py`. The plate-reader schema
  moved to `platereader/constants.py` and `PlateReaderData` to
  `platereader/data.py` — both re-exported from the package, so
  `from cdk.instruments.platereader import ...` is unchanged.
- **Breaking — renames.** `apply_ratio` → `compute_read_ratio`;
  `fit_calibration_curve` → `fit_standard_curve`; the `plot_curves` wrapper →
  `plot_data`; `wavelength_cols` → `spectrum_columns`.
  `CalibrationModel` / `CALIBRATION_MODELS` keep their names: a *calibration
  model* is the invertible math, a *standard curve* is one fitted to the
  standard wells.
- **Breaking — `blank_data`'s `window=` is replaced** by `window_start=` /
  `window_end=`, following the Python slice convention (negative is relative to
  each well's own last timepoint, positive absolute, `None` unbounded). The old
  `window=1h` is now `window_start=-1h`, which is also the default.
- **Breaking — a standard curve fit on a kinetic block now reads the trailing
  hour** by default, and collapses each standard well to one point rather than
  one point per timepoint. Pass `window_start=None` for the old whole-run
  behavior. Endpoint blocks have no Time axis and are unaffected.
- **Breaking — a standard curve is fit on every row with a value in
  `known`**, not on the rows named `standard_name`, which is gone.
  `known` is now the first positional argument:
  `fit_standard_curve("[Fluorescein] (uM)")`. Delete `standard_name=`, and
  leave `known` blank for wells outside the curve. Each concentration can now
  carry its own `Name`, so `Name`-based plots and `average_kinetics` keep them
  apart instead of pooling the whole curve. `StandardCurve.points` keeps each
  well's `Name`. `analysis.utils.fitting.fit_standard_curve` follows
  (`standard_name` / `name_col` removed), and `compute_window_means` averages
  the rows it is handed instead of looking up a name. An unknown keyword to
  `fit_standard_curve` now raises `TypeError`; it used to be ignored.
  A standard well with no readings in the window (e.g. every read over range)
  is named in a warning and left out of the fit, rather than failing with
  sklearn's "Input contains NaN"; fewer than two concentrations left raises.
- **Breaking — `standardize()` writes `Data_standardized`**, not a column
  named after `known`. The old name overwrote the platemap's `known` column,
  which now also picks the standard wells, so a standardized block looked like
  every row was a standard. Code that reads the result by name
  (`out.data["pH"]`) should read `out.data["Data_standardized"]` or
  `out.active_data_column`; the axis label is unchanged (`"Estimated pH"`).
  `Kinetics` results' `Standardized to` now names the quantity (`pH`) rather
  than the column.
- **Breaking — a standard curve is one read.** `fit_standard_curve` raises when
  the standard wells span several reads; fit on `select(read=...)`.
  `standardize()` leaves rows from reads the curve was not fit on NaN, with a
  warning, where it used to convert them with the wrong read's curve.
- **Breaking — `StandardCurve.plot()` returns a `sns.FacetGrid`**, not an
  `Axes`, and `ax=` is gone; seaborn's figure-level functions cannot draw into
  a caller's Axes. `g.axes.flat[0]` recovers one. In exchange it takes
  `labels=`, `show_plot=`, `facet_kws=`, `col=`, `hue=` and forwards
  `**kwargs`, like the other helpers in `viz.plotting`.
- **Breaking — `Kinetics.plot_summary()` now excludes standards and blanks from
  its curves panel** by default (`exclude_types=(STANDARD, BLANK)`, matching
  `Kinetics.plot`). Its bar panels come from the fit results, which
  `kinetic_analysis` already strips of those wells, so the two halves of the
  figure previously described different sets of wells. Pass
  `exclude_types=None` for the old view.
- **Breaking — a platemap merge now drops wells it does not describe.**
  `merge_platemap` inner-joins instead of left-joining, naming the dropped
  wells in a warning. Previously those rows were kept with NaN platemap
  columns — including `Date` and `Experiment`, which are part of the reference
  match key, so the rows turned to NaN at the first `.blank()` or
  `.normalize()` anyway, reported there as a reference-matching problem rather
  than an incomplete platemap. Same rows lost, at a point where the reason is
  still legible. If the platemap and the data share **no** wells at all, this
  now raises instead of returning an empty frame — that is the `"A1"` vs
  `"A01"` mistake, and the message shows both conventions.
- **Breaking — `group_by=None` now means ungrouped.** The default is
  `ID_COLUMNS`, written literally in the signature so a tooltip shows it.
  Previously `None` meant "use the six-column default" in the reference core
  and "no grouping" one module away.
- The reference is a **mean of well means**, not a mean over rows: a well's own
  offset does not shrink however long you watch it, so only averaging over more
  wells reduces it. Identical on data where every well shares a timepoint grid;
  differs only when readings are missing.
- Rows with no matching reference come back **NaN with a warning** (a left
  join) rather than silently vanishing.
- The ratio pairs numerator with denominator along **whichever axis the columns
  sweep**, derived per read, rather than from the block's declared format — so
  a block downgraded to `endpoint` while still sweeping a wavelength pairs at
  matching wavelength instead of in stored row order.
- `PlateReaderDataFormat` is a `StrEnum`, so `"kinetic"` and the member are
  interchangeable wherever a format is accepted.
- `window_start` defaults to the string `"auto"` — the trailing hour when
  collapsing, the full trace per timepoint — so the default reads in a
  signature tooltip. An unrecognized string names the valid options.

### Fixed

- `Kinetics.plot()` drew the V_max arrow and the τ_ss label off the curve on
  any fit with drift or an offset. Both anchored on algebraic reconstructions
  (`L/2`, `L·α + c`) that omit the drift term, while the tangent beside them
  included it; on a `sigmoid_drift_offset` fit the arrow missed by `c + b(t₀−τ)`.
  They now evaluate the fitted curve, as the τ_lag label already did.
- `Kinetics.plot_summary()` drew `Good Fit` dots in two colours with no key,
  because the strip plot was created with `legend=False`. One legend per row is
  restored on the last bar panel, titled with the R² threshold. (The bar hue
  legend stays off: its hue is the same column as its x axis, so it would only
  repeat the tick labels.)
- A platemap date written as `20260416` rather than `2026-04-16` loaded as
  `1970-01-01 00:00:00.020260416`. `validate_platemap` passed it, because the
  wrong reading is a perfectly good datetime.
- `plot_curves(format="kinetic")` — the documented string override — silently
  rendered kinetic data as an endpoint bar chart.
- `normalize_data_to_standards` used an inner join, silently dropping every row
  in a group that had no standard.
- Endpoint ratio pairing was not reproducible: the fallback to stored row order
  was sorted with a non-stable quicksort that permuted the two reads
  differently.
- `StandardCurve.plot()` accepted `**kwargs` and never read them, so
  `curve.plot(palette=..., height=...)` ran, changed nothing and said nothing.
  Unknown keywords now raise.
- The standard-curve annotation unpacked `(slope, intercept)`, so any model in
  `CALIBRATION_MODELS` without exactly two parameters raised. It is now built
  from `result.param_names`.
- The standard-curve plot drew the block's active column rather than the column
  that was fit, so an explicit `data_column=` drew one column with the other's
  line over it.

### Removed

- `apply_reference`, `ReferenceStrategy` and its three subclasses — 107 lines
  of per-format dispatch, replaced by two column-level questions (a time window
  and `per_timepoint`).
- `RatioStrategy` and its three subclasses.
- `instruments/platereader/transforms.py`.
