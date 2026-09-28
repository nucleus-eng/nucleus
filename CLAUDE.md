# CLAUDE.md (cdk)

Development guide for the `cdk` Python package. The user-facing pipeline docs are at [docs/discovery_plate_pipeline.md](docs/discovery_plate_pipeline.md) — start there for the workflow itself; this file covers how to develop in the package. Microscopy has its own reference at [docs/microscopy.md](docs/microscopy.md).

## Commands

```bash
poetry install                            # install deps
PYTHONPATH=src poetry run pytest          # run all tests
poetry run black .                        # format (line length 79)
poetry run flake8 .                       # lint
poetry run pre-commit run --all-files     # pre-commit hooks
```

Calculator and orchestrator scripts:

```bash
# Full chain (DOE generation if [doe] is configured, then calculator):
PYTHONPATH=src poetry run python -m cdk.calculators.orchestrate <experiment-dir>

# Calculator only (when the conditions CSV already exists):
PYTHONPATH=src poetry run python src/cdk/calculators/discovery_plate_concentration_pipeline.py \
  --experiment-dir <experiment-dir>

# DOE subcommands (rarely needed directly — the orchestrator wraps these):
PYTHONPATH=src poetry run python src/cdk/calculators/doe.py lhc bounds.csv 20
PYTHONPATH=src poetry run python src/cdk/calculators/doe.py ratio-sweep ratio_sweep_params.toml
PYTHONPATH=src poetry run python src/cdk/calculators/doe.py standards-curve standards_params.toml
PYTHONPATH=src poetry run python src/cdk/calculators/doe.py concat doe.csv standards.csv --output combined.csv
```

## Package Layout

Source lives at `src/cdk/` (hence `PYTHONPATH=src` for direct script invocation). The package is organized by domain:

```
src/cdk/
├── calculators/          experiment design + liquid-handling math (CSV/TOML in, CSV out)
│   ├── orchestrate.py                          end-to-end runner (DOE → calculator)
│   ├── discovery_plate_concentration_pipeline.py   master-mix solver + titration volumes
│   ├── experiment_config.py                    experiment.toml loader + schema
│   ├── validation.py                           pre-flight checks (never raises)
│   ├── naming.py                               reagent column-name canonicalization
│   ├── doe.py                                  LHS / ratio-sweep / standards generators
│   ├── platemap_maker.py                       384-well plate ID assignment
│   └── sweep_calculator.py                     legacy s-mix / sweep calculator (used by instrument/ protocols)
├── instruments/          instrument-facing I/O and parsing
│   ├── platemap.py                             load/validate/merge platemaps (PlatemapColumn, WellType)
│   ├── platereader/                            plate-reader object API (see "Plate Reader Analysis")
│   └── opentrons/                              Opentrons helpers (config, logging)
├── analysis/             scientific analysis on parsed data
│   ├── cell/
│   │   ├── raw_image_process.py                plate zarr → Cellpose → measurement CSV (see "Microscopy Analysis")
│   │   ├── analysis.py                         measurement CSV → population plots; owns the shared column/channel naming
│   │   ├── segmentation_qc.py                  per-object crops with mask outlines (plot_cell_grid)
│   │   └── microscopy.py                       deprecated shim — re-exports the three above
│   ├── cytosol/
│   │   ├── reference.py                        window_mask, select_window, compute_window_means, compute_reference_values, combine_with_reference, blank_data, normalize_data_to_standards
│   │   ├── ratio.py                            compute_read_ratio (contracts the Read axis)
│   │   ├── plotting.py                         plot_data (format-aware chart dispatch)
│   │   └── db.py                               CytosolDB (on-disk experiment database)
│   └── utils/
│       ├── kinetics.py                         kinetic_analysis, kinetic_analysis_per_well, average_kinetics
│       └── fitting.py                          curve fits (sigmoid_drift, etc.) + fit_standard_curve
├── lib/
│   └── imaging.py                              sphere_volume, normalized_sphere_intensity
├── viz/
│   └── plotting.py                             shared plot helpers: plot_curves, plot_bars, plot_scatter, plot_plate, plot_fit_overlay, plot_standard_curve
├── logging/                                    logging configuration
├── assemble/             (placeholder — discovery_plate.py not yet implemented)
└── utils/                                      (vestigial; fitting.py is a stub note — real fitting is analysis/utils/)
```

> **Refactor in progress.** `assemble/` and `utils/` are transitional: `assemble/discovery_plate.py` is an empty placeholder, and `utils/fitting.py` is a one-line note pointing at the real `analysis/utils/fitting.py`. Don't import from them.

## Discovery Plate Pipeline

A discovery-plate experiment is described by a single `experiment.toml` in the experiment directory. Sibling CSVs (`reagents.csv`, `bounds.csv`, …) and TOMLs (`ratio_sweep_params.toml`, `standards_params.toml`) are referenced by relative path. Schema lives in [experiment_config.py](src/cdk/calculators/experiment_config.py); user docs in [docs/discovery_plate_pipeline.md](docs/discovery_plate_pipeline.md).

**Module map:**

| Module | Role |
|---|---|
| [orchestrate.py](src/cdk/calculators/orchestrate.py) | `run_experiment(dir)` — reads `[doe.*]` sub-tables (all generator settings inline; no sibling TOMLs), runs each configured generator (`lhs`/`ratio_sweep`/`standards`/`control`/`external`), concats their outputs into `[files].samples_final_concs`, then runs the calculator. Idempotent: the orchestrator never reads its own output as input. Externally-supplied designs are loaded via `[doe.external].source` (an explicit input path) — distinct from the `samples_final_concs` output path. |
| [discovery_plate_concentration_pipeline.py](src/cdk/calculators/discovery_plate_concentration_pipeline.py) | `run_pipeline(experiment_dir, cfg)` — base master-mix solver + per-well titration volumes. The CLI is a thin wrapper. |
| [experiment_config.py](src/cdk/calculators/experiment_config.py) | Loader and schema for `experiment.toml`. Single source of truth for `PIPELINE_DEFAULTS`. |
| [validation.py](src/cdk/calculators/validation.py) | Pre-flight `validate(experiment_dir, cfg) -> list[Issue]`. Never raises. Used by the Marimo app for live feedback. |
| [naming.py](src/cdk/calculators/naming.py) | Reagent column-name canonicalization — `normalize_reagent_name`, `normalize_unit`, `format_reagent_column_name`, `split_concentration_column_name`, `column_key`, plus the presentation helpers `format_bracketed_column_name`, `canonical_name_map`, and `normalize_column_name`. Single source of truth so the pipeline calculator, `doe.py` generators, and the orchestrator's coverage check all agree on what counts as the same reagent (e.g. `[PMix] (mg/mL)` ↔ `pmix mg/ml`). |
| [doe.py](src/cdk/calculators/doe.py) | `generate_doe` (LHS), `generate_ratio_sweep`, `generate_standards_dilution_curve`, `concat_conditions_csvs`. Library functions + CLI subcommands. |
| [platemap_maker.py](src/cdk/calculators/platemap_maker.py) | 384-well plate ID assignment (rows A–P, cols 1–24). |

**Solver (`solve_base_master_mix_fold`).** Finds a feasible master-mix fold between `f_min` (set by dead volume across all conditions) and `f_max` (set by the most concentrated stock). If no feasible fold exists, it raises — typical causes are stock concentrations too low or `min_pipetting_vol_ul` too high.

**`Type` column behavior.** Every row in the conditions CSV carries a `Type` column naming where the row came from. The orchestrator's generators tag their own output: `lhs`, `ratio_sweep`, `standards`, `control`. Rows from a pre-existing `samples_final_concs` file (only included when `[doe].append_to_existing = true`) are tagged `external`. The calculator routes the conditions CSV on `Type`: `"standards"` rows take the simple dilution path (`compound_vol + buffer_vol = final_rxn_vol_ul`, no master mix); every other type goes through the master-mix path. Both are merged before well IDs are assigned, so the output plate layout is contiguous.

**Control coverage assertion.** When `[doe.control]` is configured, the orchestrator enforces (post-concat, pre-write) that every reagent column in non-control rows is also in the control row. Comparison runs on canonicalized `(reagent, unit)` keys via [naming.py](src/cdk/calculators/naming.py)'s `column_key`, so columns that differ only in casing, brackets, or unit spelling (`[PMix] (mg/mL)` vs `pmix mg/ml`) match. To opt a varying reagent (e.g. `vioC`) into the control baseline, add it to `fixed_rxn_concs` with value `0`.

**Canonical column-name normalization.** Every reagent column in every CSV the orchestrator emits is rewritten into the form `[<canonical_reagent>] <unit>` before concat. The canonical reagent comes from the optional `reagent_canonical_name` column in `reagents.csv` (fallback: the `reagent` column). The canonical unit comes from the `units` column in `reagents.csv` (collapses `mg/mL` ↔ `mg/ml` to one spelling). Brackets are kept around the reagent only — no parens on the unit. This means `[PMix] (mg/mL)` from an external file and `pmix mg/ml` from a control row collapse to the same column (`[PMix] mg/ml`) after normalization, so concat produces one column per reagent rather than two.

**Per-generator `fixed_reagents` fallback.** Each non-standards generator (`lhs`, `ratio_sweep`, `external`) accepts a `fixed_reagents = "..."` setting in its sub-table. When unset, it falls back to `[files].fixed`. Matching uses normalized keys, and existing columns win — so LHS sweeping `vioC` while `fixed_rxn_concs` lists `vioC = 0` doesn't error or get overwritten; the sweep value is preserved. This ensures every row has the proper concentration for every fixed reagent, so the master-mix solver sees them and includes them in the base master mix.

**Outputs:** `base_master_mix.csv`, `samples_titration.csv`, `samples_titration_labcraft.csv` (well-indexed for the liquid handler), plus an in-place update of the reagents CSV with a `master_mix` row.

## Plate Reader Analysis

Plate-reader parsing and transforms live in the [instruments/platereader/](src/cdk/instruments/platereader/) package, built around an immutable object API.

**Loading.** `load_platereader_data(data_file, platemap_file=None, platereader=None)` ([loader.py](src/cdk/instruments/platereader/loader.py)) auto-selects a loader by file extension and returns a `PlateReaderResult`. `data_file` and `platemap_file` each take a local path or an `http(s)` URL; URL handling (detection, name/extension without the query string, the browser `User-Agent` the server requires, fetch-into-memory) lives in [lib/remote.py](src/cdk/lib/remote.py), shared with the microscopy loader. Loaders subclass `PlateReaderLoader` ([base.py](src/cdk/instruments/platereader/base.py)) and self-register via the `@plate_loader(name=..., extensions=[...])` decorator; importing the class in [loaders/__init__.py](src/cdk/instruments/platereader/loaders/__init__.py) is what populates the registry. Currently only **BioTek** is registered ([loaders/biotek.py](src/cdk/instruments/platereader/loaders/biotek.py)). The original ~2100-line function-based pipeline is retained under [legacy/platereader.py](src/cdk/instruments/platereader/legacy/platereader.py) — see [Legacy plate-reader API](#legacy-plate-reader-api) below.

**`PlateReaderResult`** ([result.py](src/cdk/instruments/platereader/result.py)) is a `Sequence` of `PlateReaderData` blocks (one per read configuration), plus shared `metadata` and an optional merged `platemap`. Index/slice it, use the `.plate` accessor, or `.take(which=None)` to concatenate blocks (all, by `PlateReaderDataFormat`, or by index list) into a single `PlateReaderData`. The merge primitive itself lives on the block (`PlateReaderData._concat`, static); `take` passes the whole list to it (single-pass format resolution + warnings), and `block_a | block_b` (`PlateReaderData.__or__`) is the 2-block convenience form. Merge requires identical lineages (`ValueError` otherwise); required columns must line up (mismatch warns) while optional optics columns union (NaN-filled); `endpoint`+`spectrum` downgrades to `endpoint` (warn); no modality guard.

**`PlateReaderData`** ([data.py](src/cdk/instruments/platereader/data.py)) is a frozen dataclass: a normalized long-form `data` frame, a `format` (`KINETIC` / `ENDPOINT` / `SPECTRUM`), and an immutable `lineage` tuple of `Transform`s. Transforms return *new* instances rather than mutating:

- `.blank(blank_name="Blank", per_timepoint=False, group_by=None, window_start=..., window_end=...)` — subtract a named blank reference (name-based); writes the `Data_blanked` column.
- `.normalize(standard_name, per_timepoint=False, group_by=None, window_start=..., window_end=...)` — divide by a named control reference → dimensionless; writes `Data_normalized`. Not supported for `SPECTRUM`.
- `.compute_reference_values(name, ...)` — the reference itself, as a Series indexed by its match key, using the same defaults `.blank()` and `.normalize()` use. Lets you see what a standard actually read before dividing by it.

Both transforms delegate to [analysis/cytosol/reference.py](src/cdk/analysis/cytosol/reference.py) and differ only in operator and output column. `per_timepoint=False` (the default) collapses the reference to one scalar per match key; `per_timepoint=True` matches it timepoint by timepoint, which is the remedy for a drifting blank. Window bounds follow the Python slice convention — negative is relative to each well's own last timepoint, positive is absolute, `None` is unbounded. `window_start` defaults to `"auto"`, which is the trailing hour when collapsing and the full trace per-timepoint.
- `.fit_kinetics(data_column=None, fit_function_name="sigmoid_drift", group_by=...)` → a `Kinetics` object. This is **curve-fit based**; the legacy rolling-window steady-state detection (`find_steady_state` / `SteadyStateMethod`) is intentionally **not** ported. Fitting delegates to `cdk.analysis.utils.kinetics.kinetic_analysis`, which in turn uses fit functions from [analysis/utils/fitting.py](src/cdk/analysis/utils/fitting.py).
- `.fit_standard_curve(known, model="linear", data_column=None, window_start=..., window_end=...)` → a `StandardCurve`, consumed by `.standardize(curve, label=None)`, which writes the estimate to `Data_standardized` (never over the `known` column, which stays the platemap's record of which wells are standards) and labels its axis `label`, or `"Estimated <known>"` by default. One curve per read: standards spanning several reads raise (`select(read=...)` first), and `.standardize()` leaves rows from other reads NaN with a warning, as `.blank()` / `.normalize()` do for unmatched rows. Standard wells with no readings in the window (over range) are named in a warning and left out of the fit. The **`known` column picks the wells**: every row with a value in it is part of the curve, and a blank cell means "not a standard". So each concentration can carry its own `Name` and `Name`-based views keep them apart, while `.blank()` / `.normalize()` stay name-based because they point at one condition, not a series. Each standard **well** contributes one point, averaged over the window — so a kinetic block gives one point per well, not one per timepoint, and a known value read in three wells gives three points. The well is the replicate unit for the same reason it is in `.blank()`, and weighting every row by `1/n_well` instead would land on the identical fit, since every row of a well shares its `known` value. Window bounds and their `"auto"` default (the trailing hour) are the sibling transforms'; endpoint blocks have no Time axis, so the window is a no-op there. The fit itself delegates to `cdk.analysis.utils.fitting.fit_standard_curve`, over the collapsed points from `reference.compute_window_means`.

Blank/normalize operate on an ordered measurement axis `RAW < BLANKED < NORMALIZED` (see `Measurement` in [lineage.py](src/cdk/instruments/platereader/lineage.py)); re-applying a transform at or below an existing stage truncates the now-stale downstream columns. Provenance is queryable via `active_data_column`, `is_blanked`, `is_normalized`, `is_standardized`, and `normalized_to`. Inspect/visualize with `.view(level="standard"|"full"|"minimal")`, `.columns`, `.shape`, `.head()`, `.plot(...)` (format-aware lines/scatter with lineage-derived axis labels), `.plot_plate(...)`, and `.to_json(...)`.

**Row selection.** Indexing is row-first: `prd[<boolean mask>]` (or a slice) returns a *new* `PlateReaderData` over those rows (format/lineage/metadata preserved, index reset; empty selection raises). Use `.data[...]` for column or positional access — a string/list-of-strings/int key raises `TypeError`, and the class is explicitly non-iterable. `prd.select(...)` is the pandas-free equivalent for scientists: explicit keyword-only fields (`well`, `read`, `read_name`, `modality`, `name`, `type` — so editors can hint them) matched by membership (scalar or list), multiple fields AND-ed, a field left `None` treated as not provided — e.g. `prd.select(type="Standard")`, `prd.select(read=["fluor:579,616", "od:600"])`. `PlateReaderResult.take(..., modality=...)` routes through the same row-selection path. `prd.select_time(window_start=, window_end=, per_well=False)` is the sibling for time windows — a separate method because `select`'s contract is membership while a window is a range predicate; bounds follow the reference core's slice convention (negative is relative to the last timepoint, positive absolute, `None` unbounded, inclusive both ends), `per_well` chooses whether "the last timepoint" means the end of the run (default) or each well's own, and the two chain (`prd.select(type="Sample").select_time(window_start=-1h)`). Both raise rather than filter by something absent: no `Time` column is a `KeyError`, no bounds at all a `TypeError`. Underneath, both `select_time` and the module-level `select_window` apply the same `window_mask`. **Format is acquisition provenance, not a property of the rows that survive** — selection carries it over untouched, so a spectrum filtered to one wavelength still reports `spectrum`, for the same reason lineage and metadata survive.

**`Kinetics`** ([kinetics.py](src/cdk/instruments/platereader/kinetics.py)) holds the per-group fit `results` (a **flat** frame with canonical column names from the `KineticOutput` enum: `Steady State`, `Completion Time`, `Completion Threshold`, `Max Velocity`, `Max Velocity Time`, `Lag Time`, `Fit Function`, `Fit Params`, `R^2`, `Drift`, `Good Fit`) plus an immutable back-pointer to the `PlateReaderData` they were fit on. `.summary` drops the raw `Fit Params` column; `.analysis_frame()` resets the group index, joins per-well platemap design variables via `Well`, and joins `Reader Type` via `Reader ID`. Plotting methods:

- `.plot(col="Name", ...)` — **primary view**: per-group curves with the fit overlaid (max-velocity tangent, steady-state lines, Vmax / lag / completion annotations); port of legacy `plot_kinetics`. Annotations anchor on the **fitted curve** (`fit_function(t, *params)`), not on a reconstruction of it, so they stay on the trace for `sigmoid_drift(_offset)` fits. The steady-state hline stays at the reported `Steady State`, which is drift-free by design — see the convention note below.
- `.plot_data(...)` — passthrough to the source data's plain format-aware curves (`source.plot()`).
- `.plot_summary(..., exclude_types=(STANDARD, BLANK))` — per-experiment time-series + one bar column per kinetic parameter; port of legacy `plot_summary`. `exclude_types` applies to the **curves** panel only: the bars come from `results`, which `kinetic_analysis` already stripped of standards and blanks, so the default keeps the two halves of the figure describing the same wells. Pass `None` to draw every well. The `Good Fit` dot colours (R² against `GOOD_FIT_R_SQUARED`) get one key per row, on the last bar panel.
- `.plot_response(x, y, hue=None, kind=None)` — fit response (e.g. `"Steady State"`, `"Max Velocity"`) vs a design variable; scatter for numeric `x`, bar for categorical, `kind=` to force.

**What the kinetic numbers mean.** The fit is `sigmoid + drift + offset`, and the reported parameters treat those terms differently on purpose: the **drift** `b` is an artifact (evaporation, bleaching, probe drift) and is excluded from every reported number; the **offset** `c` is the baseline the reaction starts from and is included wherever the output is a *level*. So `Steady State = L·α + c` (a level, offset in), `Max Velocity = k·L/4` (a rate — offset-invariant by construction, so there is nothing for it to include), and `Lag Time = t₀ − 2/k`, which is invariant to both. Lag is measured where the max-velocity tangent meets the curve's **own baseline** `c + b(t−τ)`, not where it crosses `y=0`; the drift and offset cancel from that intersection, which is why one formula serves all three fit functions. Do not "correct" it. The pH chain is the clearest case for including the offset: it is what makes `Steady State` an absolute pH rather than a ΔpH.

**`StandardCurve`** ([standardcurve.py](src/cdk/instruments/platereader/standardcurve.py)) is the same shape one level over: the fitted `result`, an immutable back-pointer to the `PlateReaderData` it was fit on, and the provenance of that fit — `points` (the collapsed frame actually fit, one row per standard well), `data_column` (the column fit, which need not be the block's active one) and `window` (the *resolved* bounds, not `"auto"`). `.summary()` tabulates parameters + R²; `.apply(series)` inverts the model; `.plot(...)` forwards to `viz.plotting.plot_standard_curve`, a figure-level helper like the rest of that module — it returns a `sns.FacetGrid` and takes `hue=`, `col=`, `labels=`, `facet_kws=`, `show_points=`, `show_error_bars=`, `annotate=`, plus `**kwargs` to `FacetGrid`. It draws `points`, so markers, error bars and line all describe the numbers the fit saw, and the error bars at each known value are the spread BETWEEN wells. The annotation is built from `result.param_names`, so a model that is not a `(slope, intercept)` pair still renders. The distinction the names carry: a **calibration model** (`CalibrationModel`, `CALIBRATION_MODELS` in [analysis/utils/fitting.py](src/cdk/analysis/utils/fitting.py)) is the invertible math — `fit`/`predict`/`invert`, numbers only; a **standard curve** is one of those fitted to the standard wells.

**Where the math lives.** `instruments.platereader` holds what it takes to *read* a file: loaders, the normalized schema, platemap merge, `PlateReaderData`/`PlateReaderResult` and their lineage. Everything they call lives under `cdk.analysis` — the reference core ([cytosol/reference.py](src/cdk/analysis/cytosol/reference.py)), the read ratio ([cytosol/ratio.py](src/cdk/analysis/cytosol/ratio.py), which pairs numerator with denominator along whichever axis the COLUMNS vary on — `x_column`: wavelength for a spectrum, Time for a kinetic run, nothing for an endpoint — and does not consult the declared format, so a block downgraded to `endpoint` while still sweeping a wavelength pairs at matching wavelength rather than in stored order), kinetics fitting ([utils/kinetics.py](src/cdk/analysis/utils/kinetics.py)) and calibration fitting ([utils/fitting.py](src/cdk/analysis/utils/fitting.py)). Every analysis method on `PlateReaderData` has the same shape: resolve the active column, delegate, record a `Transform`, return a new instance. `Kinetics` and `StandardCurve` stay in `platereader` — they hold immutable back-pointers to `PlateReaderData` and exist to be returned from its methods, so they are one object graph. Because `analysis` imports `platereader.constants`, those delegating imports are function-local. Module layering runs one way: `constants` (leaf) <- `data` <- `result`. [constants.py](src/cdk/instruments/platereader/constants.py) defines the normalized schema (`MetadataColumn`, `PlateReaderDataColumn`, `ReadModality`, `PlateReaderDataFormat`) and the introspection over it (`infer_format`, `spectrum_columns`) plus `ID_COLUMNS`, the columns identifying one measurement series (session, instrument, experiment, well, read) — reference transforms group by them, the ratio drops `Read`, the reference drops `Well`. It imports only `platemap`, which keeps it a leaf every other module can depend on. Platemaps are loaded/validated/merged by [instruments/platemap.py](src/cdk/instruments/platemap.py) (`load_platemap`, `validate_platemap`, `merge_platemap`).

### Legacy plate-reader API

The pre-refactor, function-based pipeline is preserved verbatim under
[legacy/platereader.py](src/cdk/instruments/platereader/legacy/platereader.py), importable as
`cdk.instruments.platereader.legacy`. Reach for it when you need behavior the new object API does
not (yet) cover — chiefly the **rolling-window steady-state** analysis (deliberately not ported)
and the wider instrument set the old loader handled (BioTek Cytation/Synergy, Revvity Envision,
Promega Glomax). It is DataFrame-in / DataFrame-out — there are no `PlateReaderData` /
`PlateReaderResult` objects and no lineage.

Key entry points:

- `load_platereader_data(data_file, platemap_file=None, platereader=None)` → long-form DataFrame
  (`Well, Row, Column, Time, Seconds, Temperature (C), Read, Data`). The parser is picked from the
  `device` field of the `[date]-[device]-[experiment]` filename convention (or the `platereader=`
  override); per-reader parsers are `read_biotek_cdk`, `read_cytation`, `read_envision`.
- `blank_data(data, blank_type="Blank")` — background subtraction.
- `kinetic_analysis` / `kinetic_analysis_per_well` / `kinetic_analysis_summary`, and the
  steady-state path `find_steady_state(data, window=3, ...)` / `estimate_steady_state_for_well(...)`
  with the `SteadyStateMethod` enum (`LOWEST_VELOCITY`, `MAXIMUM_VALUE`, `VELOCITY_INTERCEPT`).
- `normalize_data_to_controls(...)`, plus plotting helpers `plot_plate`, `plot_curves`,
  `plot_kinetics`, `plot_steadystate`, `plot_summary`, `plot_main_effects`.

```python
from cdk.instruments.platereader import legacy

df = legacy.load_platereader_data("20260604-cytation-myexpt.txt", platemap_file="platemap.csv")
df = legacy.blank_data(df, blank_type="Blank")
kin = legacy.kinetic_analysis(df, group_by=["Name", "Read", "Well"])
ss = legacy.find_steady_state(df, window=3)
legacy.plot_plate(df)
```

Caveats: the module keeps **mutable module-level state** (`set_active_data_column` /
`get_active_data_column`, the default for `data_column=None`) and defines its own `PlateReaderData`
as a `NamedTuple` — distinct from, and not interchangeable with, the new frozen-dataclass
`PlateReaderData`. Treat it as a frozen reference implementation: prefer the object API for new code,
and don't extend the legacy module.

## Microscopy Analysis

Cellpose segmentation and single-liposome analysis of high-content microscopy data. Full reference in [docs/microscopy.md](docs/microscopy.md) — that document describes current behavior as-is, including known rough edges.

`analysis/cell/` is a package of three pipeline-stage modules:

| Module | Role |
|---|---|
| [raw_image_process.py](src/cdk/analysis/cell/raw_image_process.py) | Plate zarr → Cellpose → per-object measurements → CSV. Also owns the NGFF accessors and the Cellpose model lifecycle. GPU-bound, run once per dataset. |
| [analysis.py](src/cdk/analysis/cell/analysis.py) | CSV/parquet → optional platemap merge → population plots. Pandas + seaborn only; no zarr, no GPU. |
| [segmentation_qc.py](src/cdk/analysis/cell/segmentation_qc.py) | CSV **and** zarr → per-object crops with mask outlines (`plot_cell_grid`). |

`raw_image_process` and `analysis` communicate only through the CSV on disk. `segmentation_qc` spans both — it reads the CSV to pick objects but the zarr for pixels, and re-runs Cellpose when stored labels are missing or stale, so it needs the plate itself and a GPU. `plot_cell_grid`'s `image_path` takes a local path or a URL (`https://`, `s3://`); remote works but is slow, since every frame is fetched whole.

[microscopy.py](src/cdk/analysis/cell/microscopy.py) remains as a **deprecated shim** re-exporting the public surface, so existing notebooks keep working; new code should import from the owning module or from the package (`from cdk.analysis.cell import load, plot_cell_grid`). Importing the package pulls in torch and cellpose via `raw_image_process` — import `analysis` directly to avoid them. `lib/` still has no `__init__.py` and resolves as an implicit namespace package.

**Input.** An OME-NGFF v0.5 HCS plate zarr produced upstream by `cephla-ingest` (in [instrument/cephla/](../instrument/cephla/), outside this package). Layout is `<row>/<col>/<field>/<pyramid level>`, axes `t, c, z, y, x`, spatial units micrometers, one `scale` coordinate transform per pyramid level. Channel labels come from `ome.omero.channels[].label`. Opened with `ngff_zarr.from_hcs_zarr`.

**Processing.** `process_dataset(dataset_path, pyramid_level=0, write_labels=False, segment_channel=None, target_wells=None, target_timepoints=None)` walks wells → fields → timepoints. Per frame, `process_frame` runs Cellpose on the segmentation channel, then `skimage.measure.regionprops_table` on all channels, and appends the result to `<dataset_name>.csv` **relative to the current working directory** (an existing CSV is first renamed to `<name>.csv.<ctime ISO8601>`). `process_datasets(paths, pyramid_level=2)` wraps a list — note the differing default.

- **Segmentation channel:** the first match from `DEFAULT_SEGMENT_CHANNELS = ["Rhodamine", "Alexa Fluor 647"]` unless overridden. These are membrane dyes — segmentation runs on the membrane, not the reporter. No match logs an error and `return`s, abandoning the whole dataset.
- **Pixel spacing:** `_get_spacing_microns` reads the level's `scale` transform and converts via `pint`, so measurements stay in real units at any pyramid level. Object size *in pixels* still changes 4× per level, which is what Cellpose responds to. `pyramid_level` is effectively the only segmentation knob exposed.
- **Cellpose usage:** `models.CellposeModel(gpu=True)` once per dataset, then `model.eval(frame)` with **no** `diameter`, `flow_threshold`, `cellprob_threshold`, `normalize`, or `batch_size`; `flows`/`styles` are discarded and frames are not batched. Because `data` is already `data[t]`, the array reaching `eval` is `(1, y, x)` — a singleton z, not a 2D plane. Segmentation quality is not measured anywhere: no QC output, no mask overlay, no test.
- **Derived measurements:** `Volume (um^3)` and `Intensity Norm` come from `sphere_volume` / `normalized_sphere_intensity` in [lib/imaging.py](src/cdk/lib/imaging.py); `Circularity` is `4π·area/perimeter²`. `_rename_regionprops` maps scikit-image slugs to display names via `ANALYSIS_REGIONPROPS`, appending ` (channel)` for names in `ANALYSIS_REGIONPROPS_WITH_CHANNEL`. A list value in `ANALYSIS_REGIONPROPS` names each axis of a multi-valued property (`centroid` → `Centroid Y (um)`, `Centroid X (um)`); CSVs written before that carry a duplicated `Centroid` column, which `pd.read_csv` surfaces as `Centroid`/`Centroid.1` and `segmentation_qc` still reads.

**Output.** One CSV row per object per timepoint per well: geometry columns in µm, per-channel `Intensity Mean/Max/STD/Min/Sum/Norm`, plus `Timepoint`, `Dataset`, `Well` (the well path with `/` stripped, e.g. `M4`), and `Pyramid Level` (the level the run was measured at — `plot_cell_grid` defaults to it rather than making the caller remember). `Label` is Cellpose's per-frame integer and is **not stable across timepoints** — each frame is segmented independently and relabelled `1..N`. Verified on the playground dataset: a label's centroid moves 190–1600 µm between consecutive frames while the nearest actual object is 13–21 µm away, and that nearest object carries the same id 0–15% of the time. Grouping by `Label` yields convincing but fictitious single-object traces; all time-series views must be population aggregates until a tracking step exists. See [docs/microscopy.md](docs/microscopy.md#output-csv-schema).

**Analysis.** `load(data_path, platemap_path=None, sample=DEFAULT_SAMPLE_COUNT, minutes_per_timepoint=None)` reads `.csv` or `.parquet`, local or over HTTPS (URLs are detected before any `Path()` conversion, and remote parquet needs the browser-like `User-Agent` in `PARQUET_STORAGE_OPTIONS`); an unknown extension returns `None` rather than raising. A platemap is inner-merged on `Well` with plain `pd.read_csv` — not yet the library reader in [instruments/platemap.py](src/cdk/instruments/platemap.py) — and wells it fails to match are named in a warning, since an inner join dropping every row otherwise reads as an empty dataset. `minutes_per_timepoint` derives a `Time (min)` column that every plot then uses as its x axis. `sample=N` thins the largest well to about N objects on the way in, proportionally across the others; `subsample(data, N, by=..., random_state=...)` is the same thinning exposed for a frame already in hand — no longer required by any plot, but what makes a crowded fogplot sparse enough to pick individual objects out of; pass `by=[hue, time]`, since a fogplot's slot is a condition *and* a timepoint while the default counts per well.

**Axis resolution.** Every plot takes `hue`, `facet`, `time` and `value`, each `None` by default, so one call works with or without a platemap: `plot_quantile_ribbon(data)` groups by `Well`, `plot_quantile_ribbon(data, hue="Osmolarity (mM)", facet="Lipid")` crosses the two factors. Unset, `hue` resolves through `label_column` (`Name` if a platemap was merged, else `Well`), `time` through `time_column` (`Time (min)` if present, else `Timepoint`), `value` through `intensity_column` (the first channel found in the `Intensity Mean (…)` columns — the reporter). `facet` is never guessed. `plot_summary` is the exception on `value`: it draws several measurements at once, so it takes `channels=` (one name or a list, each a channel or a full column) in place of the `value` / `channel` pair. `analysis.py` also owns the column and channel naming (`DIAMETER_COLUMN`, `INTENSITY_COLUMN`, `channels`, `factor_levels`, `factor_palette`, `quantile_table`, `positive_gate`) that `segmentation_qc` imports from it; it is the lowest module in the package and imports nothing from it.

**Plots.** `plot_summary` (**acquisition** QC — object count and per-channel medians over time, `channels=` naming which to panel and in what order, `normalize=True` for fold change off each condition's first timepoint; not to be confused with `plot_cell_grid`'s segmentation QC), `plot_size`, `plot_intensity`, `plot_fogplot`, `plot_fogplot_compare`, `plot_density_over_time` (overviews and per-object views — the fogplots draw each object as a fixed faint jittered mark, `plot_density_over_time` counts them into bins; both take any size, and which is readable is the size question, since the fog saturates on a real frame), plus `plot_quantile_ribbon`, `plot_ecdf`, `plot_positive_fraction`, `plot_size_expression` (distributions and gated populations). All return their figure, and all take `title=` to replace the derived figure title (`""` for none) — set it there rather than on the returned figure, since `fig.suptitle()` afterwards resets the size and position each plot tuned. They all exit through `_finish`, which is where the DPI and that title are applied. See [docs/microscopy.md](docs/microscopy.md#plotting).

## Code Style

- **Black:** line length 79, Python 3.11+ target.
- **Flake8:** max line length 120, ignores `E203` and `W503` (plus `F401` in `__init__.py`).
- Tests live under [tests/unit/](tests/unit), mirroring the package layout (`calculators/`, `instruments/platereader/`, `analysis/`). Run from `cdk/`.
- **Changelog:** user-visible changes go in [CHANGELOG.md](CHANGELOG.md) under `[Unreleased]` — public API added, renamed or removed, changed behavior, and bugs a notebook could have hit. Mark anything that can break existing code **Breaking** and say what to do instead. A refactor that leaves the API and the numbers untouched does not belong there; the design notes in `guidance/design/implemented/` carry that.

## Key Data Patterns

- Pandas DataFrames are the primary data structure throughout.
- Configuration is TOML/CSV; everything reads from `--experiment-dir`.
- `PYTHONPATH=src` is required for direct script invocation since source is at `cdk/src/cdk/`.
- The `rich` library is used for colored console output.
