# Dry-year early warning: predicting NZ wholesale electricity price spikes

Will the weekly average wholesale electricity price in New Zealand **spike in the next 1–4 weeks**?

This project builds an end-to-end early-warning system on free public data: a Databricks lakehouse (bronze → silver → gold Delta tables), a monthly automated pipeline, walk-forward-tested machine-learning models, calibrated price ranges, and a 4-page Power BI dashboard.

The goal is not to claim better accuracy than published research. It is to be **more useful and better built**: honest baselines, out-of-sample testing, calibrated probabilities, an alert policy with real costs, and a clear account of where the model does and doesn't work.

![Market overview](docs/figures/dashboard_1_market_overview.png)

---

## Key findings

1. **1-week-ahead warnings work.** Tested on 2024–2026 data the model never saw during tuning, the alert caught **29 of 38 spike weeks (76% recall) at 63% precision**.
2. **The model beats every simple baseline**, including "spike now → spike next week" (persistence): PR-AUC **0.68 vs 0.55** one week ahead (base rate 0.27).
3. **It sees spikes coming before they start.** On weeks where prices were still calm, the model ranked upcoming spikes **2.5–3× better than chance** at 1–3 weeks ahead. Persistence can't do this at all.
4. **Free generation data captures the dry-year signal.** Adding reconstructed hydro-lake storage did **not** reliably improve accuracy (all bootstrap confidence intervals cross zero). When lakes run low, generators shift to coal and gas, and that shows up in the free generation mix first.
5. **Price ranges are 21–42% narrower than a naive forecast at the same reliability.** After conformal calibration, both hit ~80% coverage, but the model's ranges are tighter.
6. **Winter 2024 case study:** risk rose from ~0.1 to ~0.7 in March, weeks before the main spike run began in late April. Prices then peaked at **$793/MWh** in August as storage fell to **48%** of normal.

Honest limits: 2–4-week *alerts* did not beat random alerts at the episode level, even though the 2–4-week *risk ranking* did. See [Limitations](#limitations).

---

## Architecture

```
Electricity Authority (EMI)            Databricks Free Edition (Unity Catalog)              Power BI
─────────────────────────────          ──────────────────────────────────────────          ─────────────────
Final prices  (106 monthly CSVs) ─┐    01 ingest  → bronze volume (raw files + ingest_log)
Generation    (106 monthly CSVs) ─┼──► 02 bronze  → bronze Delta tables (raw strings + lineage)
Hydro storage (24 lakes, HMD)    ─┘    03 silver  → typed, cleaned, unpivoted + dq_log
                                       04 gold    → daily_market, weekly_features, labels
                                       05 model   → back-test, warnings, price bands,     ──► 4-page dashboard
                                                    live_forecast, model summaries             (Import, SQL Warehouse)

Job: nz_price_spike_pipeline  (ingest → bronze → silver → gold → model)  · runs 07:00 NZT on the 15th of each month
```

| Layer | Tables |
|---|---|
| Bronze | `emi_prices` (37.5M rows), `generation`, `hydro_lake_storage`, `hydro_storage_capacity`, `ingest_log` |
| Silver | `prices_hh`, `generation_hh` (TP1–TP50 unpivoted), `hydro_storage_daily` (Mm³ → GWh), `dq_log` |
| Gold | `daily_market`, `weekly_features`, `hydro_baseline`, `backtest_predictions`, `spike_warnings`, `price_quantile_forecasts`, `price_band_calibrated`, `feature_importance`, `live_forecast`, `model_performance`, `model_by_year`, `calibration_h1` |

---

## Data

| Source | Coverage | Notes |
|---|---|---|
| EMI final energy prices | Jan 2018 – Oct 2026, half-hourly, ~250 nodes | Reference price = average of **OTA2201** (Ōtāhuhu, NI) and **BEN2201** (Benmore, SI) |
| EMI generation by plant | Jan 2018 – Oct 2026, half-hourly, kWh | Aggregated to fuel: hydro, geothermal, gas, coal, wind, solar, diesel, wood, battery |
| EA Hydrological Modelling Dataset | 24 lakes, daily, to 31 Dec 2025 | Converted to energy (GWh) with each scheme's storage-capacity series |

All data is free. Storage after 2025 is NZX-licensed and not used.

### Data quality (logged to `silver.dq_log` on every run)

- **Missing price day:** 2025-12-31 only. The Authority publishes December 2025 as an `_incomplete` file.
- **Negative prices:** 379 half-hours. These are real market behaviour (wet, windy nights), so they are kept.
- **Fuel codes changed over time** (`Geo`/`GEO`, `Hydro`/`HYD`, `Wind`/`WIN`…) and are standardised. `ELE` was verified as grid batteries (Rotohiko, Ruakākā Energy Park).
- **Lake code mismatch:** Lake Waitaki is `STK` in the storage files and `WTK` in the capacity file. If this weren't mapped, it would silently get no GWh value.
- **Waitaki-scheme capacity series ends 2025-04-29.** The last known conversion factor is carried forward and flagged (`factor_imputed`, 1,722 lake-days).
- **Lakes Dunstan and Roxburgh** (small run-of-river) have no GWh factor and are excluded from the GWh total.

### Storage validation

The national storage series, rebuilt from free lake data, was checked against published figures:

| Date | This project | Official |
|---|---|---|
| 2 Dec 2025 | 96% of full · 152% of mean | 102% of full · 149% of mean (Electricity Authority) |
| Apr 2025 | 88% of mean | 82% of mean (Transpower) |

It lands within 3–6 points of the official figures. The differences come from definitions (NZX controlled storage, lake set, averaging years).

---

## Method

**Target.** A week is a *spike* if its average reference price is **≥ 1.5 × the median of the previous 52 weeks**. A fixed dollar threshold would be misleading, because normal prices roughly doubled between 2018 and 2024. Using only past weeks avoids leakage. A fixed **≥ $300/MWh** label is kept as a sensitivity check.

**Features** (all known at forecast time): price relative to its recent normal, price momentum and volatility, generation shares (hydro, thermal, wind, geothermal), coal and gas GWh, 4-week change in hydro share, season (week-of-year sine/cosine), and, for model A only, national storage in GWh, % of mean, % of full, island split, and below-10th-percentile flag.

**Models**

| Model | Description |
|---|---|
| Persistence | spike now → spike later |
| Seasonal | historical spike rate for that month |
| Hydro rule | lower storage → higher risk |
| Logistic regression | standardised, class-balanced, L2 |
| LightGBM | shallow trees, regularised |
| Quantile LightGBM | P10 / P50 / P90 of price, 1–4 weeks ahead |

**Back-test.** Walk-forward by year (2022–2026). Each test year is predicted by a model trained only on earlier data, with an *h*-week gap so the label can't leak. Two feature sets: **A** = with storage (to 2025), **B** = without storage (to Oct 2026).

**Evaluation.** PR-AUC (the main metric, because spikes are only ~27% of weeks), ROC-AUC, 8-week block-bootstrap confidence intervals, per-year results, a calm-weeks-only test, Brier score and reliability bins, a cost-based alert threshold (missed spike = 4× a false alarm, at most 30% of weeks alerted, tuned on 2022–23, tested on 2024–26), episode lead time against random alerts, and pinball loss and coverage for the price ranges.

---

## Results

### Spike warning: PR-AUC, 2022–2025 (higher is better · base rate 0.27)

| Model | 1 wk | 2 wk | 3 wk | 4 wk |
|---|---|---|---|---|
| **Logistic + storage (A)** | **0.689** | 0.594 | **0.573** | **0.508** |
| **Logistic, no storage (B) · final** | 0.680 | **0.595** | 0.543 | 0.458 |
| LightGBM (B) | 0.62 | – | – | – |
| Hydro rule | 0.566 | 0.478 | 0.422 | 0.385 |
| Persistence | 0.547 | 0.491 | 0.457 | 0.426 |
| Seasonal | 0.328 | 0.305 | 0.301 | 0.304 |

Simple logistic regression beat LightGBM, which is common with only ~200 test weeks.

### The early-warning test: calm weeks only

When prices are calm now, a spike arrives within the horizon only 12–16% of the time.

| PR-AUC | 1 wk | 2 wk | 3 wk | 4 wk |
|---|---|---|---|---|
| Base rate | 0.118 | 0.137 | 0.150 | 0.163 |
| Seasonal | 0.245 | 0.178 | 0.214 | 0.233 |
| Hydro rule | 0.278 | 0.268 | 0.247 | 0.241 |
| **Logistic (B)** | **0.384** | **0.301** | 0.372 | 0.230 |
| Logistic + storage (A) | 0.374 | 0.283 | **0.394** | **0.256** |

### Alert policy: out-of-sample 2024–2026, 1 week ahead

| Hits | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|
| 29 | 17 | 9 | **63%** | **76%** |

Calibration improved the Brier score from 0.156 to 0.125 (1 week ahead).

### Price ranges after conformal calibration

| Horizon | Coverage (target 80%) | Model band | Naive band | Narrower by |
|---|---|---|---|---|
| 1 wk | 81–84% | $168 | $242 | **31%** |
| 2 wk | 81–84% | $225 | $391 | **42%** |
| 3 wk | 81–84% | $269 | $339 | **21%** |
| 4 wk | 81–84% | $266 | $342 | **22%** |

The point forecast (P50) only beats naive by 3–4% at 2–4 weeks. Weekly NZ prices are hard to predict, so the value is in the *range*, not the point.

### What drives the warnings (SHAP, logistic, 1 week ahead)

1. **Price relative to its normal level** (already elevated → higher risk)
2. **Hydro share of generation falling over 4 weeks** (the dry-year signal: generators conserving water)
3. **Season** (autumn/early-winter peak)
4. **Coal generation up, gas generation down** (tight supply, gas shortages of 2021 and 2024)

---

## Dashboard

| | |
|---|---|
| ![Market overview](docs/figures/dashboard_1_market_overview.png) | ![Early warning](docs/figures/dashboard_2_early_warning.png) |
| ![Model performance](docs/figures/dashboard_3_model_performance.png) | ![Winter 2024](docs/figures/dashboard_4_winter_2024.png) |

1. **Market overview:** latest price, price vs spike threshold, generation mix, storage vs historical mean, thermal backup
2. **Early warning:** live spike risk 1 and 4 weeks ahead, alert status, P50 price and 80% range, alert history
3. **Model performance:** model vs baselines, drivers, results by year, calibration, data-quality log
4. **Winter 2024 case study:** price, risk issued in advance, and storage, week by week

The dashboard connects to the Databricks SQL Warehouse (Import mode) and has a custom theme with clickable sidebar navigation.

---

## Limitations

- **2–4-week alerts don't beat chance at the episode level.** Thresholds tuned on calmer 2022–23 alerted on 45–64% of weeks in high-price 2024–26, and with only 11–20 spike episodes, the episode-level tests are weak. The 2–4-week *risk ranking* is useful; the alerts are not.
- **Small sample.** About 200 test weeks and 55 spike weeks, so confidence intervals are wide.
- **Spikes come in runs.** Much of the 1-week skill comes from spike runs already underway. The calm-weeks test isolates the true early-warning value.
- **Storage ends December 2025** (the free dataset), and 2025 conversion factors for the Waitaki scheme are carried forward.
- **Weekly average only:** no half-hourly spikes, no regional price differences beyond the two reference nodes.

**Future work:** adaptive (rolling) alert thresholds, weekly Transpower storage reports to extend storage past 2025, gas supply data (MBIE), and hydro inflow forecasts.

---

## Repository

```
nz-electricity-price-spikes/
├── notebooks/            Databricks notebooks (exported .py)
│   ├── 01_ingest_raw_files.py
│   ├── 02_bronze_tables.py
│   ├── 03_silver_tables.py
│   ├── 04_gold_features.py
│   └── 05_model_spike_warning.py
├── sql/00_setup_lakehouse.sql   schemas + volume
├── src/                  local download scripts (optional, same sources)
├── powerbi/              .pbix, theme, page backgrounds
├── docs/figures/         dashboard screenshots
└── data/                 (git-ignored) local raw files
```

## How to run

1. Create a free [Databricks Free Edition](https://www.databricks.com/learn/free-edition) workspace.
2. Run `sql/00_setup_lakehouse.sql` in the SQL Editor.
3. Import the five notebooks and run them in order, or create a job with tasks `ingest → bronze → silver → gold → model`. Notebook 01 downloads everything directly from the Electricity Authority.
4. Open `powerbi/nz_price_spike_dashboard.pbix`, point the Databricks connection to your SQL Warehouse (server hostname + HTTP path), and refresh.

**Stack:** Databricks (Unity Catalog, Delta Lake, PySpark, Spark SQL, Jobs), Python (pandas, scikit-learn, LightGBM, SHAP, matplotlib), Power BI (DAX), Git.

---

**Data:** Electricity Authority, Electricity Market Information (emi.ea.govt.nz) and the Hydrological Modelling Dataset. Used under the Authority's terms. This is an independent portfolio project, not affiliated with the Electricity Authority, Transpower or NZX.

**Author:** Avinash M · [GitHub](https://github.com/avinashms2104) · [LinkedIn](https://www.linkedin.com/in/avinash-m-5a879531b)
