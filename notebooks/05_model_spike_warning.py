# Databricks notebook source
# MAGIC %pip install lightgbm shap -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ---- Cell 2: walk-forward back-test (baselines vs logistic vs LightGBM, Model A vs B) ----
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from lightgbm import LGBMClassifier

df = spark.table("workspace.gold.weekly_features").toPandas()
df["week_start"] = pd.to_datetime(df["week_start"])
df = df.sort_values("week_start").reset_index(drop=True)
df["year"] = df.week_start.dt.year
# price relative to its own recent normal (prices roughly doubled 2018->2024, so ratios generalise better)
df["price_ratio"]      = df.price_avg     / df.price_median_52wk
df["price_lag1_ratio"] = df.price_lag1    / df.price_median_52wk
df["price_4wk_ratio"]  = df.price_4wk_avg / df.price_median_52wk

PRICE = ["price_ratio", "price_lag1_ratio", "price_4wk_ratio", "price_chg_1wk", "price_max_hh",
         "price_std_hh", "share_hh_over_300", "is_spike"]
GEN   = ["share_hydro", "share_thermal", "share_wind", "share_geothermal",
         "gen_coal_gwh", "gen_gas_gwh", "gen_total_gwh", "hydro_share_chg_4wk"]
HYDRO = ["storage_gwh", "storage_pct_full", "storage_pct_mean", "storage_si_gwh",
         "storage_ni_gwh", "storage_chg_4wk", "storage_below_p10"]
CAL   = ["woy_sin", "woy_cos"]
FEATS = {"A_with_storage": PRICE + GEN + HYDRO + CAL,
         "B_no_storage":   PRICE + GEN + CAL}
YEARS = {"A_with_storage": [2022, 2023, 2024, 2025],          # storage data ends Dec 2025
         "B_no_storage":   [2022, 2023, 2024, 2025, 2026]}

def ml_models():
    return {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7,
                                   min_child_samples=15, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)}

rows = []
for h in [1, 2, 3, 4]:
    y = f"y_spike_h{h}"
    for fs, feats in FEATS.items():
        for yr in YEARS[fs]:
            start = pd.Timestamp(f"{yr}-01-01")
            tr = df[(df.week_start < start - pd.Timedelta(weeks=h)) & df[y].notna() & df.price_median_52wk.notna()]
            te = df[(df.year == yr) & df[y].notna()]
            if fs.startswith("A"):
                tr, te = tr[tr.has_storage], te[te.has_storage]
            preds = {
                "persistence": te.is_spike.fillna(0).values,                                   # spike now -> spike later
                "seasonal":    te.week_start.dt.month.map(tr.groupby(tr.week_start.dt.month)[y].mean())
                                 .fillna(tr[y].mean()).values}                                  # historical rate for that month
            if fs.startswith("A"):
                preds["hydro_rule"] = (1 - te.storage_pct_mean).values                         # lower storage -> higher risk
            for name, m in ml_models().items():
                m.fit(tr[feats], tr[y].astype(int))
                preds[name] = m.predict_proba(te[feats])[:, 1]
            for name, p in preds.items():
                rows += [(h, fs, name, yr, w, int(a), float(q)) for w, a, q in zip(te.week_start, te[y], p)]

pred = pd.DataFrame(rows, columns=["horizon", "feature_set", "model", "test_year", "week_start", "actual", "score"])
spark.createDataFrame(pred).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.backtest_predictions")

def scores(g):
    return pd.Series({"n": len(g), "spikes": int(g.actual.sum()),
                      "pr_auc": average_precision_score(g.actual, g.score),
                      "roc_auc": roc_auc_score(g.actual, g.score)})

# fair comparison: same test years (2022-2025) for every model
common = pred[pred.test_year <= 2025]
summary = common.groupby(["feature_set", "model", "horizon"]).apply(scores).reset_index()
print("Base rate (share of spike weeks, 2022-2025):", round(common[common.model == "persistence"].actual.mean(), 3))
display(summary.pivot_table(index=["feature_set", "model"], columns="horizon", values="pr_auc").round(3)
               .rename(columns=lambda h: f"PR-AUC h{h}").reset_index())

# COMMAND ----------

# ---- Cell 3: is the gain real? block-bootstrap 95% CIs + per-year results ----
rng = np.random.default_rng(42)

def block_boot_diff(a, b, y, block=8, reps=1000):
    """Resample 8-week blocks (keeps spike runs together) and measure PR-AUC(a) - PR-AUC(b)."""
    n, diffs = len(y), []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    return np.percentile(diffs, [2.5, 97.5])

def get(fs, model, h):
    g = common[(common.feature_set == fs) & (common.model == model) & (common.horizon == h)]
    return g[["week_start", "actual", "score"]].sort_values("week_start")

out = []
for h in [1, 2, 3, 4]:
    m = (get("A_with_storage", "logistic", h)
         .merge(get("B_no_storage", "logistic", h)[["week_start", "score"]], on="week_start", suffixes=("_A", "_B"))
         .merge(get("A_with_storage", "persistence", h)[["week_start", "score"]].rename(columns={"score": "score_P"}),
                on="week_start"))
    y = m.actual.values
    for label, a, b in [("A logistic vs persistence", m.score_A.values, m.score_P.values),
                        ("A vs B (value of storage)", m.score_A.values, m.score_B.values)]:
        lo, hi = block_boot_diff(a, b, y)
        gain = average_precision_score(y, a) - average_precision_score(y, b)
        out.append((h, label, round(gain, 3), round(lo, 3), round(hi, 3), "yes" if lo > 0 else "no"))
display(pd.DataFrame(out, columns=["horizon", "comparison", "pr_auc_gain", "ci_low_95", "ci_high_95", "clearly_better"]))

# per-year PR-AUC (horizons 1 and 4)
yr = (common[common.model.isin(["logistic", "persistence"])]
      .groupby(["horizon", "feature_set", "model", "test_year"]).apply(scores).reset_index())
display(yr[yr.horizon.isin([1, 4])]
        .pivot_table(index=["horizon", "feature_set", "model"], columns="test_year", values="pr_auc")
        .round(2).reset_index())

# COMMAND ----------

# ---- Cell 4: the real early-warning test - predicting spikes that have NOT started yet ----
c2 = common.merge(df[["week_start", "is_spike"]], on="week_start")
calm = c2[c2.is_spike == 0]                       # weeks where there is no spike right now

print("Base rate of a spike arriving, given calm now:")
print(calm[calm.model == "persistence"].groupby("horizon").actual.agg(["mean", "sum", "count"]).round(3))

res = calm[calm.model != "persistence"].groupby(["feature_set", "model", "horizon"]).apply(scores).reset_index()
display(res.pivot_table(index=["feature_set", "model"], columns="horizon", values="pr_auc")
           .round(3).rename(columns=lambda h: f"PR-AUC h{h}").reset_index())

# is storage's contribution real on calm weeks?
out = []
for h in [1, 2, 3, 4]:
    g = lambda fs, mdl: calm[(calm.feature_set == fs) & (calm.model == mdl) & (calm.horizon == h)] \
                          [["week_start", "actual", "score"]].sort_values("week_start")
    for mdl in ["logistic", "lightgbm"]:
        m = g("A_with_storage", mdl).merge(g("B_no_storage", mdl)[["week_start", "score"]],
                                           on="week_start", suffixes=("_A", "_B"))
        y = m.actual.values
        lo, hi = block_boot_diff(m.score_A.values, m.score_B.values, y)
        gain = average_precision_score(y, m.score_A) - average_precision_score(y, m.score_B)
        out.append((h, mdl, round(gain, 3), round(lo, 3), round(hi, 3), "yes" if lo > 0 else "no"))
display(pd.DataFrame(out, columns=["horizon", "model", "storage_gain_pr_auc", "ci_low_95", "ci_high_95", "clearly_better"]))

# COMMAND ----------

# ---- Cell 5: final model (B logistic) -> calibrated probability, cost-based alerts, warning lead time ----
from sklearn.calibration import calibration_curve
FINAL_FS, FINAL_MODEL = "B_no_storage", "logistic"
fin = pred[(pred.feature_set == FINAL_FS) & (pred.model == FINAL_MODEL)].copy()

# 1) calibration: undo the prior shift caused by class_weight='balanced'
def train_rate(h, yr):
    y = f"y_spike_h{h}"
    tr = df[(df.week_start < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(weeks=h)) & df[y].notna() & df.price_median_52wk.notna()]
    return tr[y].mean()
rates = {(h, yr): train_rate(h, yr) for h in range(1, 5) for yr in fin.test_year.unique()}
pi = fin.apply(lambda r: rates[(r.horizon, r.test_year)], axis=1)
s_ = fin.score.clip(1e-6, 1 - 1e-6)
odds = s_ / (1 - s_) * pi / (1 - pi)
fin["prob"] = odds / (1 + odds)

display(pd.DataFrame([(h, round(brier_score_loss(g.actual, g.score), 3), round(brier_score_loss(g.actual, g.prob), 3),
                       round(g.actual.mean(), 3), round(g.prob.mean(), 3))
                      for h, g in fin.groupby("horizon")],
                     columns=["horizon", "brier_raw", "brier_calibrated", "actual_rate", "mean_predicted"]))
g1 = fin[fin.horizon == 1]
frac, mean_p = calibration_curve(g1.actual, g1.prob, n_bins=5, strategy="quantile")
display(pd.DataFrame({"h1_bin_mean_predicted": mean_p.round(2), "h1_bin_actual_rate": frac.round(2)}))

# 2) cost-based alert threshold: missed spike = 4, false alarm = 1. Tune on 2022-23, test on 2024-26.
COST_FN, COST_FP = 4, 1
def cost(g, t):
    a = g.prob >= t
    return COST_FN * ((~a) & (g.actual == 1)).sum() + COST_FP * (a & (g.actual == 0)).sum()
grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
rows = []
for h in range(1, 5):
    tune = fin[(fin.horizon == h) & (fin.test_year <= 2023)]
    test = fin[(fin.horizon == h) & (fin.test_year >= 2024)]
    t = grid[np.argmin([cost(tune, x) for x in grid])]
    a = test.prob >= t
    tp, fp, fn = (a & (test.actual == 1)).sum(), (a & (test.actual == 0)).sum(), ((~a) & (test.actual == 1)).sum()
    rows.append((h, t, int(a.sum()), int(tp), int(fp), int(fn),
                 round(tp / max(tp + fp, 1), 2), round(tp / max(tp + fn, 1), 2),
                 int(cost(test, t)), int(COST_FN * (test.actual == 1).sum()), int(COST_FP * (test.actual == 0).sum())))
thr = pd.DataFrame(rows, columns=["horizon", "threshold", "alerts", "hits", "false_alarms", "missed",
                                  "precision", "recall", "cost_model", "cost_never_alert", "cost_always_alert"])
display(thr)

# 3) lead time: for each spike episode (2022+), how many weeks ahead did an alert fire?
TH = dict(zip(thr.horizon, thr.threshold))
fin["alert"] = fin.prob >= fin.horizon.map(TH)
s = df.set_index("week_start").is_spike
wk1 = pd.Timedelta(weeks=1)
starts = [w for w in s.index if w.year >= 2022 and s.get(w) == 1 and s.get(w - wk1) == 0]
lead = []
for st in starts:
    warned = [h for h in range(1, 5) if fin[(fin.horizon == h) & (fin.week_start == st - h * wk1)].alert.any()]
    run, w = 0, st
    while s.get(w) == 1:
        run, w = run + 1, w + wk1
    lead.append((st.date(), run, max(warned) if warned else 0, warned))
lead = pd.DataFrame(lead, columns=["episode_start", "episode_weeks", "max_lead_weeks", "warned_at_horizons"])
print(f"Spike episodes since 2022: {len(lead)} | warned >=1 wk ahead: {(lead.max_lead_weeks > 0).sum()} | "
      f">=2 wks ahead: {(lead.max_lead_weeks >= 2).sum()}")
display(lead)

# COMMAND ----------

# ---- Cell 6: fair alert policy (max 30% of weeks) + lead time vs pure chance ----
MAX_ALERT_RATE = 0.30
rows, TH2 = [], {}
for h in range(1, 5):
    tune = fin[(fin.horizon == h) & (fin.test_year <= 2023)]
    test = fin[(fin.horizon == h) & (fin.test_year >= 2024)]
    allowed = [x for x in grid if (tune.prob >= x).mean() <= MAX_ALERT_RATE]
    t = min(allowed, key=lambda x: cost(tune, x))
    TH2[h] = t
    a = test.prob >= t
    tp, fp, fn = (a & (test.actual == 1)).sum(), (a & (test.actual == 0)).sum(), ((~a) & (test.actual == 1)).sum()
    rows.append((h, t, round(a.mean(), 2), int(tp), int(fp), int(fn),
                 round(tp / max(tp + fp, 1), 2), round(tp / max(tp + fn, 1), 2), round(test.actual.mean(), 2)))
policy = pd.DataFrame(rows, columns=["horizon", "threshold", "alert_rate_2024_26", "hits", "false_alarms",
                                     "missed", "precision", "recall", "base_rate"])
display(policy)

# lead time per spike episode, compared with random alerts at the same rate
fin["alert"] = fin.prob >= fin.horizon.map(TH2)
rate = fin.groupby("horizon").alert.mean().to_dict()
p_any   = 1 - np.prod([1 - rate[h] for h in range(1, 5)])     # chance of >=1 alert in the 4 issue weeks
p_2plus = 1 - np.prod([1 - rate[h] for h in range(2, 5)])     # chance of an alert >=2 weeks ahead
lead = []
for st in starts:
    warned = [h for h in range(1, 5) if fin[(fin.horizon == h) & (fin.week_start == st - h * wk1)].alert.any()]
    lead.append((st.date(), st.year, max(warned) if warned else 0, warned))
lead = pd.DataFrame(lead, columns=["episode_start", "year", "max_lead_weeks", "warned_at_horizons"])

for label, L in [("All episodes 2022-26", lead), ("Out-of-sample 2024-26", lead[lead.year >= 2024])]:
    n = len(L)
    print(f"{label}: {n} episodes | warned >=1 wk ahead: {(L.max_lead_weeks > 0).sum()} "
          f"(chance would give {p_any * n:.1f}) | warned >=2 wks ahead: {(L.max_lead_weeks >= 2).sum()} "
          f"(chance {p_2plus * n:.1f})")
display(lead)

# COMMAND ----------

# ---- Cell 7: what drives the warnings? (models refit on all labelled data) ----
import shap
rows = []
for h in [1, 4]:
    y = f"y_spike_h{h}"
    d = df[df[y].notna() & df.price_median_52wk.notna()]
    m = ml_models()["logistic"].fit(d[FEATS["B_no_storage"]], d[y].astype(int))
    lr = m.named_steps["logisticregression"]
    X = m.named_steps["standardscaler"].transform(m.named_steps["simpleimputer"].transform(d[FEATS["B_no_storage"]]))
    sv = shap.LinearExplainer(lr, X).shap_values(X)
    rows += [("B_logistic", h, f, round(c, 3), round(np.abs(sv[:, i]).mean(), 3))
             for i, (f, c) in enumerate(zip(FEATS["B_no_storage"], lr.coef_[0]))]

# storage model (LightGBM, 4 weeks ahead): where does lake storage rank?
dA = df[df.y_spike_h4.notna() & df.price_median_52wk.notna() & df.has_storage]
lg = ml_models()["lightgbm"].fit(dA[FEATS["A_with_storage"]], dA.y_spike_h4.astype(int))
svA = shap.TreeExplainer(lg).shap_values(dA[FEATS["A_with_storage"]])
svA = svA[1] if isinstance(svA, list) else svA
rows += [("A_lightgbm", 4, f, None, round(np.abs(svA[:, i]).mean(), 3)) for i, f in enumerate(FEATS["A_with_storage"])]

imp = pd.DataFrame(rows, columns=["model", "horizon", "feature", "std_coefficient", "mean_abs_shap"])
spark.createDataFrame(imp).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.feature_importance")

b = imp[imp.model == "B_logistic"].pivot_table(index="feature", columns="horizon",
                                               values=["std_coefficient", "mean_abs_shap"])
b.columns = [f"{a}_h{h}" for a, h in b.columns]
display(b.sort_values("mean_abs_shap_h1", ascending=False).round(3).reset_index())
display(imp[imp.model == "A_lightgbm"].sort_values("mean_abs_shap", ascending=False)
           [["feature", "mean_abs_shap"]].head(12).reset_index(drop=True))

# COMMAND ----------

# ---- Cell 8: quantile price forecast (P10 / P50 / P90), walk-forward, vs naive ----
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_pinball_loss
QS, F_B, qrows = [0.1, 0.5, 0.9], FEATS["B_no_storage"], []

for h in [1, 2, 3, 4]:
    y, t = f"y_price_h{h}", f"log_ratio_h{h}"
    df[t] = np.log(df[y].clip(lower=1) / df.price_median_52wk)      # target: future price vs recent normal
    for yr in YEARS["B_no_storage"]:
        start = pd.Timestamp(f"{yr}-01-01")
        tr = df[(df.week_start < start - pd.Timedelta(weeks=h)) & df[t].notna()]
        te = df[(df.year == yr) & df[t].notna()]
        out = te[["week_start", y, "price_avg", "price_median_52wk"]].copy()
        for q in QS:
            m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.03, num_leaves=7,
                              min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=42, verbose=-1).fit(tr[F_B], tr[t])
            out[f"q{int(q*100)}"] = np.exp(m.predict(te[F_B])) * te.price_median_52wk
            # naive: this week's price x historical quantile of the h-week price change
            out[f"naive_q{int(q*100)}"] = te.price_avg * np.exp(np.log(tr[y].clip(lower=1) / tr.price_avg).quantile(q))
        for pre in ["", "naive_"]:                                     # no crossing quantiles
            out[[f"{pre}q10", f"{pre}q50", f"{pre}q90"]] = np.sort(out[[f"{pre}q10", f"{pre}q50", f"{pre}q90"]].values, axis=1)
        out["horizon"], out["test_year"] = h, yr
        qrows.append(out.rename(columns={y: "actual_price"}))

qp = pd.concat(qrows, ignore_index=True)
spark.createDataFrame(qp).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.price_quantile_forecasts")

ev = []
for h, g in qp.groupby("horizon"):
    for name, pre in [("lightgbm_quantile", ""), ("naive", "naive_")]:
        pin = np.mean([mean_pinball_loss(g.actual_price, g[f"{pre}q{int(q*100)}"], alpha=q) for q in QS])
        cov = ((g.actual_price >= g[f"{pre}q10"]) & (g.actual_price <= g[f"{pre}q90"])).mean()
        ev.append((h, name, round(pin, 2), round(cov, 2), round((g[f"{pre}q90"] - g[f"{pre}q10"]).median(), 0),
                   round(np.abs(g.actual_price - g[f"{pre}q50"]).mean(), 1)))
display(pd.DataFrame(ev, columns=["horizon", "model", "avg_pinball_loss (lower=better)",
                                  "coverage_P10_P90 (target 0.80)", "median_band_width_$", "P50_MAE_$"]))

# COMMAND ----------

# ---- Cell 9: conformal calibration of the P10-P90 band (uses ONLY earlier years' errors) ----
cq = []
for (h, model, pre) in [(h, m, p) for h in [1, 2, 3, 4] for m, p in [("lightgbm_quantile", ""), ("naive", "naive_")]]:
    g = qp[qp.horizon == h].sort_values("week_start").copy()
    # conformity score (log scale): how far outside the band the actual price fell (negative = inside)
    g["s"] = np.maximum(np.log(g[f"{pre}q10"].clip(lower=1) / g.actual_price.clip(lower=1)),
                        np.log(g.actual_price.clip(lower=1) / g[f"{pre}q90"].clip(lower=1)))
    for yr in [2023, 2024, 2025, 2026]:
        past, cur = g[g.test_year < yr].s, g[g.test_year == yr]
        n = len(past)
        c = np.quantile(past, min(1.0, 0.80 * (1 + 1 / n)))
        lo, hi = cur[f"{pre}q10"] * np.exp(-c), cur[f"{pre}q90"] * np.exp(c)
        for w, a, l, u in zip(cur.week_start, cur.actual_price, lo, hi):
            cq.append((h, model, yr, w, a, l, u))
cq = pd.DataFrame(cq, columns=["horizon", "model", "test_year", "week_start", "actual_price", "lo80", "hi80"])

display(cq.assign(inside=(cq.actual_price >= cq.lo80) & (cq.actual_price <= cq.hi80), width=cq.hi80 - cq.lo80)
          .groupby(["horizon", "model"])
          .agg(coverage_after_conformal=("inside", "mean"), median_band_width=("width", "median"))
          .round(2).reset_index())

# keep the calibrated band for the final model (used in Power BI)
final_band = cq[cq.model == "lightgbm_quantile"].merge(
    qp[["horizon", "week_start", "q50"]], on=["horizon", "week_start"])
spark.createDataFrame(final_band).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.price_band_calibrated")

# COMMAND ----------

# ---- Cell 10: winter 2024 case study + save final warnings (for Power BI) ----
import matplotlib.pyplot as plt, matplotlib.dates as mdates
spark.sql("CREATE VOLUME IF NOT EXISTS workspace.gold.reports")

warn = fin[["horizon", "test_year", "week_start", "actual", "score", "prob", "alert"]].copy()
warn["target_week"] = warn.week_start + pd.to_timedelta(warn.horizon * 7, unit="D")
warn["threshold"] = warn.horizon.map(TH2)
spark.createDataFrame(warn).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.spike_warnings")

# risk issued 1 and 4 weeks EARLIER for each target week
cs = df[(df.week_start >= "2024-03-01") & (df.week_start <= "2024-10-31")][
        ["week_start", "price_avg", "spike_threshold", "is_spike", "storage_pct_mean", "share_hydro", "gen_coal_gwh"]]
for h in [1, 4]:
    cs = cs.join(warn[warn.horizon == h].set_index("target_week").prob.rename(f"risk_issued_{h}wk_before"), on="week_start")

fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for w in cs[cs.is_spike == 1].week_start:
    for a_ in ax:
        a_.axvspan(w, w + pd.Timedelta(days=7), color="tab:red", alpha=0.12, lw=0)
ax[0].plot(cs.week_start, cs.price_avg, lw=2, label="Weekly avg price (OTA+BEN)")
ax[0].plot(cs.week_start, cs.spike_threshold, ls="--", label="Spike threshold (1.5x 52-wk median)")
ax[0].set_ylabel("$/MWh"); ax[0].legend(loc="upper left")
ax[1].plot(cs.week_start, cs.risk_issued_1wk_before, lw=2, label="Risk issued 1 week before")
ax[1].plot(cs.week_start, cs.risk_issued_4wk_before, lw=2, label="Risk issued 4 weeks before")
ax[1].axhline(TH2[1], ls=":", c="tab:blue"); ax[1].axhline(TH2[4], ls=":", c="tab:orange")
ax[1].set_ylabel("Spike probability"); ax[1].set_ylim(0, 1); ax[1].legend(loc="upper left")
ax[2].plot(cs.week_start, cs.storage_pct_mean * 100, lw=2, c="tab:green", label="Hydro storage, % of 1990-2017 mean")
ax[2].plot(cs.week_start, cs.share_hydro * 100, lw=2, c="tab:purple", label="Hydro share of generation, %")
ax[2].axhline(100, ls=":", c="grey"); ax[2].set_ylabel("%"); ax[2].legend(loc="lower left")
ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.suptitle("Winter 2024 dry year: did the early warning fire before prices spiked? (red = spike weeks)", fontsize=13)
fig.tight_layout()
fig.savefig("/Volumes/workspace/gold/reports/winter_2024_case_study.png", dpi=150)
display(fig)
display(cs.round(3))

# COMMAND ----------

# ---- Cell 11: LIVE forecast - scores the latest available week (what the dashboard shows) ----
latest = df[df.price_median_52wk.notna()].iloc[[-1]]
issued = latest.week_start.iloc[0]
rows = []
for h in [1, 2, 3, 4]:
    # 1) spike probability: final model refit on ALL labelled history, then prior-corrected
    y = f"y_spike_h{h}"
    tr = df[df[y].notna() & df.price_median_52wk.notna()]
    m = ml_models()["logistic"].fit(tr[FEATS["B_no_storage"]], tr[y].astype(int))
    s = m.predict_proba(latest[FEATS["B_no_storage"]])[0, 1]
    pi = tr[y].mean()
    o = s / (1 - s) * pi / (1 - pi)
    p = o / (1 + o)
    # 2) price band: quantile models refit on all history, widened with conformal score from the back-test
    t = f"log_ratio_h{h}"
    trq = df[df[t].notna()]
    qs = sorted(float(np.exp(LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.03,
                    num_leaves=7, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    random_state=42, verbose=-1).fit(trq[F_B], trq[t]).predict(latest[F_B]))[0]
                    * latest.price_median_52wk.iloc[0]) for q in QS)
    g = qp[qp.horizon == h]
    sc = np.maximum(np.log(g.q10.clip(lower=1) / g.actual_price.clip(lower=1)),
                    np.log(g.actual_price.clip(lower=1) / g.q90.clip(lower=1)))
    c = np.quantile(sc, min(1.0, 0.80 * (1 + 1 / len(sc))))
    rows.append((h, issued, issued + pd.Timedelta(weeks=h), float(p), int(p >= TH2[h]), float(TH2[h]),
                 qs[0] * np.exp(-c), qs[1], qs[2] * np.exp(c)))

live = pd.DataFrame(rows, columns=["horizon", "issued_week", "target_week", "spike_prob", "alert",
                                   "alert_threshold", "price_lo80", "price_p50", "price_hi80"])
spark.createDataFrame(live).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.live_forecast")
display(live.round(3))

# COMMAND ----------

# ---- Cell 12: summary tables for the Power BI "Model performance" page ----
# 1) PR-AUC by model x horizon (2022-2025, all weeks)
s1 = summary[["feature_set", "model", "horizon", "pr_auc", "roc_auc", "n", "spikes"]].copy()
s1["scope"] = "all_weeks"
# 2) PR-AUC on calm weeks (early-warning test)
s2 = res[["feature_set", "model", "horizon", "pr_auc", "roc_auc", "n", "spikes"]].copy()
s2["scope"] = "calm_weeks"
perf = pd.concat([s1, s2], ignore_index=True)
perf["label"] = perf.model.map({"logistic": "Logistic", "lightgbm": "LightGBM", "persistence": "Persistence",
                                "seasonal": "Seasonal", "hydro_rule": "Hydro rule"}) + \
                perf.feature_set.map({"A_with_storage": " + storage", "B_no_storage": ""})
spark.createDataFrame(perf).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.model_performance")

# 3) PR-AUC by test year (1 week ahead): final model vs persistence
by_year = (common[(common.horizon == 1) &
                  (((common.feature_set == "B_no_storage") & (common.model == "logistic")) |
                   ((common.feature_set == "A_with_storage") & (common.model == "persistence")))]
           .groupby(["model", "test_year"]).apply(scores).reset_index())
spark.createDataFrame(by_year[["model", "test_year", "pr_auc"]]).write.mode("overwrite") \
     .option("overwriteSchema", True).saveAsTable("workspace.gold.model_by_year")

# 4) calibration bins (1 week ahead, final model)
g1 = fin[fin.horizon == 1].copy()
g1["bin"] = pd.qcut(g1.prob, 5, labels=False, duplicates="drop")
cal = g1.groupby("bin").agg(predicted=("prob", "mean"), actual=("actual", "mean"),
                            weeks=("actual", "size")).reset_index()
spark.createDataFrame(cal).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("workspace.gold.calibration_h1")

display(perf.pivot_table(index=["scope", "label"], columns="horizon", values="pr_auc").round(3).reset_index())