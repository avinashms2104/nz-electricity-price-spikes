# Databricks notebook source
# 04_gold_features
# Silver -> Gold: daily market table (for Power BI) + weekly model table (features + labels).
from pyspark.sql import functions as F, Window as W
import math

S, G = "workspace.silver", "workspace.gold"
REF_NODES  = ["OTA2201", "BEN2201"]   # Otahuhu (NI) + Benmore (SI) reference nodes
SPIKE_MULT = 1.5                      # spike: weekly price >= 1.5 x median of previous 52 weeks
ABS_SPIKE  = 300.0                    # sensitivity label: weekly price >= $300/MWh
FUELS = ["Hydro", "Geothermal", "Gas", "Coal", "Wind", "Solar", "Diesel", "Wood", "Battery", "Other"]

def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{G}.{name}")
    return spark.table(f"{G}.{name}")

wk = lambda c: F.date_trunc("week", F.col(c)).cast("date")   # Monday week start

# ---------- 1. PRICE (reference = average of OTA + BEN each half-hour) ----------
hh = (spark.table(f"{S}.prices_hh").filter(F.col("node").isin(REF_NODES))
      .groupBy("trading_date", "trading_period")
      .agg(F.avg("price_nzd_mwh").alias("ref_price"),
           F.avg(F.when(F.col("node") == "OTA2201", F.col("price_nzd_mwh"))).alias("ota_price"),
           F.avg(F.when(F.col("node") == "BEN2201", F.col("price_nzd_mwh"))).alias("ben_price")))

price_aggs = [F.avg("ref_price").alias("price_avg"), F.avg("ota_price").alias("price_ota"),
              F.avg("ben_price").alias("price_ben"), F.max("ref_price").alias("price_max_hh"),
              F.stddev("ref_price").alias("price_std_hh"),
              F.avg((F.col("ref_price") > ABS_SPIKE).cast("double")).alias("share_hh_over_300"),
              F.count("*").alias("n_half_hours")]
daily_price  = hh.groupBy(F.col("trading_date").alias("date")).agg(*price_aggs)
weekly_price = hh.groupBy(wk("trading_date").alias("week_start")).agg(*price_aggs)

# ---------- 2. GENERATION MIX (GWh per day by fuel, shares) ----------
gen = spark.table(f"{S}.generation_hh")
daily_gen = (gen.groupBy(F.col("trading_date").alias("date"))
                .pivot("fuel", FUELS).agg(F.sum("kwh") / 1e6).na.fill(0.0))
for f in FUELS:
    daily_gen = daily_gen.withColumnRenamed(f, f"gen_{f.lower()}_gwh")
daily_gen = (daily_gen
    .withColumn("gen_total_gwh", sum(F.col(f"gen_{f.lower()}_gwh") for f in FUELS))
    .withColumn("share_hydro",      F.col("gen_hydro_gwh") / F.col("gen_total_gwh"))
    .withColumn("share_thermal",   (F.col("gen_gas_gwh") + F.col("gen_coal_gwh") + F.col("gen_diesel_gwh")) / F.col("gen_total_gwh"))
    .withColumn("share_wind",       F.col("gen_wind_gwh") / F.col("gen_total_gwh"))
    .withColumn("share_geothermal", F.col("gen_geothermal_gwh") / F.col("gen_total_gwh")))
# weekly = average day in the week (fair for partial weeks)
weekly_gen = daily_gen.groupBy(wk("date").alias("week_start")).agg(
    *[F.avg(c).alias(c) for c in daily_gen.columns if c != "date"])

# ---------- 3. HYDRO STORAGE (national GWh, vs 1990-2017 baseline = no leakage) ----------
hy = spark.table(f"{S}.hydro_storage_daily").filter("gwh_per_mm3 IS NOT NULL")
nat = (hy.groupBy("date").agg(
          F.sum("storage_gwh").alias("storage_gwh"),
          F.sum("cap_gwh").alias("storage_cap_gwh"),
          F.sum(F.when(F.col("island") == "SI", F.col("storage_gwh"))).alias("storage_si_gwh"),
          F.sum(F.when(F.col("island") == "NI", F.col("storage_gwh"))).alias("storage_ni_gwh"),
          F.count("storage_gwh").alias("n_lakes"))
       .filter("n_lakes = 22"))
baseline = (nat.filter("year(date) BETWEEN 1990 AND 2017")
              .groupBy(F.month("date").alias("m"), F.dayofmonth("date").alias("d"))
              .agg(F.avg("storage_gwh").alias("storage_mean_gwh"),
                   F.expr("percentile_approx(storage_gwh, 0.1)").alias("storage_p10_gwh"),
                   F.count("*").alias("baseline_years")))
save(baseline, "hydro_baseline")
daily_hydro = (nat.filter("date >= '2018-01-01'")
    .join(baseline, (F.month("date") == F.col("m")) & (F.dayofmonth("date") == F.col("d")), "left")
    .drop("m", "d", "n_lakes")
    .withColumn("storage_pct_full", F.col("storage_gwh") / F.col("storage_cap_gwh"))
    .withColumn("storage_pct_mean", F.col("storage_gwh") / F.col("storage_mean_gwh"))
    .withColumn("storage_below_p10", (F.col("storage_gwh") < F.col("storage_p10_gwh")).cast("int")))
# weekly = end-of-week value (what is actually known when the forecast is made)
weekly_hydro = (daily_hydro.withColumn("week_start", wk("date"))
    .withColumn("rn", F.row_number().over(W.partitionBy("week_start").orderBy(F.col("date").desc())))
    .filter("rn = 1").drop("rn", "date", "baseline_years"))

# ---------- 4. DAILY MARKET TABLE (Power BI) ----------
daily_market = save(daily_price.join(daily_gen, "date", "left").join(daily_hydro, "date", "left"), "daily_market")

# ---------- 5. WEEKLY MODEL TABLE: features + labels ----------
w = W.orderBy("week_start")
f = weekly_price.join(weekly_gen, "week_start", "left").join(weekly_hydro, "week_start", "left")
for k in range(1, 5):
    f = f.withColumn(f"price_lag{k}", F.lag("price_avg", k).over(w))
f = (f.withColumn("price_4wk_avg",     F.avg("price_avg").over(w.rowsBetween(-3, 0)))
      .withColumn("price_chg_1wk",     F.col("price_avg") - F.col("price_lag1"))
      .withColumn("storage_chg_4wk",   F.col("storage_gwh") - F.lag("storage_gwh", 4).over(w))
      .withColumn("hydro_share_chg_4wk", F.col("share_hydro") - F.lag("share_hydro", 4).over(w))
      .withColumn("week_of_year", F.weekofyear("week_start"))
      .withColumn("woy_sin", F.sin(2 * math.pi * F.col("week_of_year") / 52))
      .withColumn("woy_cos", F.cos(2 * math.pi * F.col("week_of_year") / 52))
      .withColumn("has_storage", F.col("storage_gwh").isNotNull())
      # spike threshold from the PREVIOUS 52 weeks only
      .withColumn("hist_weeks",       F.count("price_avg").over(w.rowsBetween(-52, -1)))
      .withColumn("price_median_52wk", F.percentile_approx("price_avg", 0.5).over(w.rowsBetween(-52, -1)))
      .withColumn("spike_threshold",  F.when(F.col("hist_weeks") >= 52, SPIKE_MULT * F.col("price_median_52wk")))
      .withColumn("is_spike",         (F.col("price_avg") >= F.col("spike_threshold")).cast("int"))
      .withColumn("is_spike_abs",     (F.col("price_avg") >= ABS_SPIKE).cast("int")))
for h in range(1, 5):
    f = (f.withColumn(f"y_spike_h{h}", F.lead("is_spike", h).over(w))
          .withColumn(f"y_spike_abs_h{h}", F.lead("is_spike_abs", h).over(w))
          .withColumn(f"y_price_h{h}", F.lead("price_avg", h).over(w)))
leads = [F.col(f"y_spike_h{h}") for h in range(1, 5)]
f = f.withColumn("y_spike_any_4wk",
        F.when(sum(l.isNull().cast("int") for l in leads) == 0, F.greatest(*leads)))
weekly = save(f.orderBy("week_start"), "weekly_features")

# ---------- 6. SUMMARY ----------
display(weekly.groupBy(F.year("week_start").alias("year")).agg(
    F.count("*").alias("weeks"),
    F.round(F.avg("price_avg"), 0).alias("avg_price"),
    F.round(F.avg("spike_threshold"), 0).alias("avg_threshold"),
    F.sum("is_spike").alias("spike_weeks"),
    F.sum("is_spike_abs").alias("weeks_over_300"),
    F.round(F.avg("storage_pct_mean"), 2).alias("avg_storage_pct_mean"),
    F.round(F.avg("share_thermal"), 3).alias("avg_thermal_share")).orderBy("year"))