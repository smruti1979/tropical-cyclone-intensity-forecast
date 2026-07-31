# Hybrid Machine Learning and Data Assimilation Framework for Tropical Cyclone Intensity Prediction
<img width="1408" height="768" alt="pipeline" src="https://github.com/user-attachments/assets/2e6426f5-faa0-40cb-b501-a5960e7dc5e4" />

A lightweight, CPU-only proof of concept combining AI/ML with a data-assimilation-style
fusion step for tropical cyclone **intensity** forecasting.
## Pipeline Architecture
```mermaid
graph TD
    %% Define Styles and Colors
    classDef input fill:#f8f9fa,stroke:#6c757d,stroke-width:2px;
    classDef process fill:#e8f4fd,stroke:#2b82c9,stroke-width:2px;
    classDef engine fill:#fef9e7,stroke:#f1c40f,stroke-width:2px;
    classDef da fill:#f5eef8,stroke:#8e44ad,stroke-width:2px;
    classDef output fill:#e8f8f5,stroke:#2ecc71,stroke-width:3px,stroke-dasharray: 5 5;

    %% Workflow Nodes
    subgraph 1. Data Ingestion [ships_parser.py]
        A[Raw SHIPS Tracking Files] -->|Tokenized Text Stream| B(Extract ATCF Storm IDs)
    end
    class A,B input;

    subgraph 2. Feature Engineering [features.py]
        B --> C[Isolate Environmental Predictors<br>SST, Wind Shear, Mid-level RH]
        C --> D[Compute 24h Target Tendency<br>ΔWind = VMAX t+24 - VMAX t]
    end
    class C,D process;

    subgraph 3. Background Generation [train_model.py]
        D --> E[ML Engine: XGBoost Regressor]
        E --> F[Generate Background Forecast State<br>x_b = wind_kt + ml_pred_delta]
    end
    class E,F engine;

    subgraph 4. Data Assimilation [kalman_fusion.py]
        F --> H[Sequential Scalar Kalman Filter]
        G[Simulated Satellite Obs<br>y with Error Covariance R] --> H
        H --> I[Calculate Kalman Gain K<br>K = P_b / P_b + R]
    end
    class G,H,I da;

    subgraph 5. Evaluation [evaluate.py]
        I --> J((Optimal Analysis State<br>Final Combined Intensity))
    end
    class J output;
```

The ML model predicts intensity *tendency* (change over 24h) from environmental
predictors. That prediction becomes the **background** in a scalar Kalman filter,
which is then fused with an observation to produce the **analysis** — the same
mathematical structure used in real DA systems (EnKF/4D-Var), just scaled down
to a single scalar update so it runs instantly on a laptop.

## Quick start

```bash
pip install -r requirements.txt
python train_model.py      # generates synthetic data, trains XGBoost, saves validation predictions
python evaluate.py         # runs the Kalman fusion step, prints/saves the comparison table
python plot_results.py     # saves comparison_bar_chart.png and storm_timeseries_example.png
```

Runs end-to-end with **synthetic data by default** (see `data_loader.py`), so can
demo it immediately. Swap in real data when you have time (see below).

## Files

| File | Purpose |
|---|---|
| `data_loader.py` | Synthetic data generator + real IBTrACS/SHIPS loaders |
| `features.py` | Lag features, tendency target, storm-level train/val split |
| `train_model.py` | Trains XGBoost tendency model, computes baselines |
| `kalman_fusion.py` | The scalar Kalman fusion ("DA step") — the core POC contribution |
| `evaluate.py` | Compares persistence / climatology / ML / ML+fusion |
| `plot_results.py` | Bar chart + example storm time series |
| `ships_parser.py` | Parser for SHIPS `lsdiag*.dat` developmental predictor files |
| `run_real_data.py` | End-to-end run on real SHIPS data (parse -> features -> train -> report) |
| `diagnostics.py` | Hard-evidence checks on the parsed/feature data before trusting any RMSE number (see below) |

## Results on synthetic data (your numbers will vary run to run)

| Method | RMSE (kt) |
|---|---|
| Persistence | 8.37 |
| Climatology trend | 8.37 |
| ML only (XGBoost) | 6.49 |
| Observation alone | 4.61 |
| **ML + Kalman fusion (DA)** | **3.75** |

## Results on real data (North Atlantic, 1982–2023, SHIPS developmental file)

Run via `run_real_data.py` + `evaluate.py` after the parser fixes below, and verified
against `diagnostics.py` (631 parsed storms, 566 storms survive feature engineering,
425/141 train/val split, 14,328 rows, 0 duplicate `(storm_id, time)` rows, 100% SST
coverage):

| Method | RMSE (kt) | MAE (kt) |
|---|---|---|
| Persistence | 18.01 | 12.69 |
| Climatology trend | 17.72 | 12.28 |
| ML only (XGBoost) | 14.96 | 10.69 |
| Observation alone | 10.01 | 7.99 |
| **ML + Kalman fusion (DA)** | **8.31** | **6.54** |

Kalman gain ≈ 0.69 (P_b ≈ 224 kt², std ≈ 14.96 kt; R = 100 kt², std = 10 kt, currently
a placeholder — see **Tuning the DA step** below).

The fusion step beats every individual component — that's the core result to
present: DA doesn't just add ML on top of a NWP-like system, it optimally
*combines* imperfect model guidance with imperfect observations. Real-data
RMSE is naturally higher than the synthetic run (real predictors are noisier
and the target genuinely harder to forecast), which is expected and a good
sign the pipeline isn't leaking information — see below.

## Verifying real-data results before you trust them

Real SHIPS `.dat` parsing is fragile enough that a suspiciously *good* number
is more likely a bug than a breakthrough. During development, three parsing
issues each independently produced an implausibly low RMSE (a small fraction
of a knot). Before presenting any real-data number, run:

```bash
python diagnostics.py data/lsdiaga_1982_2023_sat_ts.dat
```

This checks, with hard evidence rather than eyeballing:

- **(a) Train/val storm disjointness** — no storm_id appears in both splits.
- **(b) No duplicate `(storm_id, time)` rows** — guards against SHIPS case
  windows overlapping and injecting near-identical rows into the lag/target
  shifts (each SHIPS case embeds a full −12h…+120h series; without
  deduplication, adjacent 6-hourly cases for the same storm produce heavily
  overlapping rows).
- **(c) Fraction of rows with non-null `sst`** — catches a silently
  mismatched `FIELD_MAP` label (see below) rather than a real predictor gap.

All three must pass before an RMSE number is worth showing anyone. `run_real_data.py`
also raises immediately if it detects only one storm in the parsed data (rather
than silently training and validating on the same rows).

## Bugs found and fixed during review (worth knowing if you touch `ships_parser.py`)

SHIPS `lsdiag*.dat` files have a couple of format quirks that are easy to
get wrong and that produce plausible-looking-but-wrong data rather than a
crash. Documented here so a future edit doesn't reintroduce them:

1. **Field labels sit at the END of each line, not the start.**
   e.g. `9999 9999 20 25 30 40 ... VMAX` — the label is the *last* token.
   Assuming label-first silently swaps which values map to which field
   (this produced an early, wrong build with 1000+ kt "winds").
2. **Some fields carry an age-tag as a separate trailing token**, e.g.
   `... RSST    0` or `... DSST    1` — the real field label is the fusion
   of the two (`RSST0`, `DSST1`), not either token alone.
3. **`RSST` (raw/observed SST) is genuinely sparse (~14% coverage, flat
   across all 40 years)** — this is very likely a cloud-cover limitation on
   satellite SST retrieval, not a bug. We instead map SST from **`CSST`**
   (climatological SST), which has ~100% coverage matching the other
   "always available" fields. This is a real methodological simplification:
   `CSST` reflects the typical SST for that location/season, not the live
   observed ocean state during the storm. Worth one sentence of disclosure
   in a demo, alongside the honest scope notes below.
4. **Case-window overlap**: each SHIPS case embeds an entire −12h…+120h
   verification series, and cases are issued every ~6h for an active storm,
   so naively expanding every case's full window into rows produces heavy
   duplication of the same real-world `(storm_id, time)`. `ships_parser.py`
   now takes only the lead-time-0 ("nowcast") slot per case, giving one row
   per real 6-hourly step.

Current `FIELD_MAP`:

```python
FIELD_MAP = {
    "VMAX": "wind_kt",
    "MSLP": "pressure_mb",
    "LAT": "lat_raw",
    "LON": "lon_raw",
    "RHMD": "rh_mid",
    "COHC": "ocean_heat_content",
    "CSST": "sst_raw",      # climatological SST -- consistently available,
                             # unlike RSST which needs a cloud-free satellite pass
    "U200": "shear_raw",     # PROXY: 200 hPa zonal wind as a shear proxy if SHRD is absent
    "VMPI": "potential_intensity",
}
```

If you add more fields, re-run `--peek` and `diagnostics.py` before trusting
any resulting RMSE change.

## Plugging in real data

### 1. Download

- **IBTrACS** (best track): https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/
  Pick e.g. `ibtracs.NA.list.v04r01.csv` (North Atlantic) — smaller and enough for a demo.
- **SHIPS developmental predictors**: https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/development_data/
  Pick e.g. `lsdiaga_1982_2023_sat_ts.dat` (Atlantic). This is the important one —
  it already contains *both* the environmental predictors and the observed
  best-track intensity at each 6-hourly forecast time for each case, so it's
  enough on its own to build the whole training set.

Put both files under `data/`.

### 2. Parse and validate SHIPS before trusting it at scale

```bash
python ships_parser.py data/lsdiaga_1982_2023_sat_ts.dat --peek 1
```

This prints the raw text of the first case alongside what got parsed out of
it — compare the two by eye. Remember: **field labels are the last token on
each line**, and some fields carry a separate trailing age-tag digit (see
Bugs section above). If a field looks shifted or a predictor is unexpectedly
sparse/missing, check `FIELD_MAP` in `ships_parser.py` and confirm the actual
trailing label/tag present in your file.

Then run the full diagnostic before trusting anything downstream:

```bash
python diagnostics.py data/lsdiaga_1982_2023_sat_ts.dat
```

### 3. Run the real pipeline

```bash
python run_real_data.py data/lsdiaga_1982_2023_sat_ts.dat
```

This parses the file, builds features, trains XGBoost, and reports the same
persistence/climatology/ML comparison as `train_model.py`, but on real storms.
It saves `outputs/val_predictions_real.csv` — point `evaluate.py` at that file
(or copy it over `val_predictions.csv`) to get the Kalman-fusion comparison
on real data.

Optional: `python run_real_data.py data/lsdiaga_....dat data/ibtracs.NA.list.v04r01.csv`
cross-checks/fills SHIPS' own intensity values against an independent IBTrACS
match (nearest time, per storm) using `merge_with_ibtracs()` in `run_real_data.py`.
Note: the SHIPS `.dat` file is always the **first** argument; IBTrACS is only
ever the optional second argument (passing IBTrACS as the first argument will
silently parse to zero rows, since `run_real_data.py` always parses argument 1
with the SHIPS fixed-format parser).

### 4. Missing predictor columns are handled gracefully

If a field in `FIELD_MAP` doesn't match your file's actual labels, that
column is dropped with a warning rather than crashing — the model just
trains on whatever predictors were found. Check the warning and fix
`FIELD_MAP` if something important is missing. If a field silently drops to
0% or near-0% coverage rather than triggering the "not found" warning, that's
usually a label/age-tag mismatch (see Bugs section) rather than a genuine
data gap — verify with `diagnostics.py` before assuming the gap is real.

## Tuning the DA step

`kalman_fusion.py`'s `ScalarKalmanFusion` takes two knobs:
- `background_error_var` (P_b): how much you trust the ML forecast. Estimated
  automatically from validation residuals in `evaluate.py`.
- `obs_error_var` (R): how much you trust the observation. **Currently a
  placeholder (`R = 100 kt²`, i.e. 10 kt std)** — real intensity estimates
  (Dvorak technique, aircraft recon, scatterometer) have well-documented but
  *different* uncertainty in the literature. Since the Kalman gain is
  sensitive to the P_b/R ratio (currently gain ≈ 0.69 on real data), pick one
  real observation type for your narrative and swap in its literature value
  before presenting a final number.

Lower R relative to P_b -> analysis leans more on the observation.
Lower P_b relative to R -> analysis leans more on the ML background.

## Honest scope notes

This is **not** a full NWP + EnKF/4D-Var cycling system — that needs a
dynamical model (e.g. WRF) and HPC resources. What's demonstrated here is the
same *mathematical principle* DA is built on (optimal fusion of a prior and
an observation, weighted by their respective uncertainties), applied to
scalar intensity rather than full 3D model states. it's a legitimate simplification, not a shortcut.

Two more honest simplifications worth stating alongside it:
- **SST is climatological (`CSST`), not a live satellite observation** —
  it reflects the typical SST for that location/season, not the actual
  ocean state during the storm.
- **`R` (observation error variance) is currently a placeholder**, not yet
  tied to a specific real observation type's documented uncertainty.
