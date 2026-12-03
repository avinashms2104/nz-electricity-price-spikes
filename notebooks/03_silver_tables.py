# Databricks notebook source
# 03_silver_tables
# Bronze -> Silver: typed, de-duplicated, reshaped, standardised and validated.
#   silver.prices_hh           half-hourly price, every node
#   silver.generation_hh       half-hourly generation per plant (unpivoted), standard fuel names
#   silver.hydro_storage_daily daily storage per lake, converted to GWh
#   silver.dq_log              data-quality results for every run

import re
from pyspark.sql import functions as F, Window as W

B, S = "workspace.bronze", "workspace.silver"
dq = []

def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.{name}")
    return spark.table(f"{S}.{name}")

# ---------- 1. PRICES ----------
p_raw = spark.table(f"{B}.emi_prices")
p = (p_raw.select(
        F.to_date("tradingdate").alias("trading_date"),
        F.col("tradingperiod").cast("int").alias("trading_period"),
        F.col("pointofconnection").alias("node"),
        F.col("dollarspermegawatthour").cast("double").alias("price_nzd_mwh"))
     .filter("trading_date IS NOT NULL AND trading_period BETWEEN 1 AND 50 AND price_nzd_mwh IS NOT NULL")
     .dropDuplicates(["trading_date", "trading_period", "node"]))
prices = save(p, "prices_hh")

n_raw, n_clean = p_raw.count(), prices.count()
rng = prices.agg(F.min("trading_date").alias("a"), F.max("trading_date").alias("b")).first()
all_days = spark.sql(f"SELECT explode(sequence(DATE'{rng.a}', DATE'{rng.b}')) AS trading_date")
missing = [r.trading_date.isoformat() for r in
           all_days.join(prices.select("trading_date").distinct(), "trading_date", "left_anti")
                   .orderBy("trading_date").collect()]
ref_days = (prices.filter(F.col("node").isin("OTA2201", "BEN2201"))
                  .groupBy("node").agg(F.countDistinct("trading_date").alias("d")).collect())
dq += [("prices_hh", "rows_raw", n_raw), ("prices_hh", "rows_clean", n_clean),
       ("prices_hh", "rows_dropped", n_raw - n_clean),
       ("prices_hh", "date_range", f"{rng.a} to {rng.b}"),
       ("prices_hh", "missing_days", f"{len(missing)}: {missing[:10]}{' ...' if len(missing) > 10 else ''}"),
       ("prices_hh", "negative_prices", prices.filter("price_nzd_mwh < 0").count())]
dq += [("prices_hh", f"days_{r.node}", r.d) for r in ref_days]

# ---------- 2. GENERATION (wide TP1..TP50 -> long, standard fuel names) ----------
FUEL_MAP = {"Hydro": "Hydro", "HYD": "Hydro", "Geo": "Geothermal", "GEO": "Geothermal",
            "Wind": "Wind", "WIN": "Wind", "Solar": "Solar", "SOL": "Solar",
            "Gas": "Gas", "Coal": "Coal", "Diesel": "Diesel", "Wood": "Wood", "ELE": "Battery"}
fuel_map = F.create_map(*[F.lit(x) for kv in FUEL_MAP.items() for x in kv])

g = spark.table(f"{B}.generation")
tp_cols = [c for c in g.columns if re.fullmatch(r"tp\d+", c)]
ids = ["site_code", "poc_code", "nwk_code", "gen_code", "fuel_code", "tech_code", "trading_date"]
gen = (g.unpivot(ids, tp_cols, "tp", "kwh")
        .select(F.to_date("trading_date").alias("trading_date"),
                F.regexp_extract("tp", r"\d+", 0).cast("int").alias("trading_period"),
                "site_code", "poc_code", "gen_code", "fuel_code", "tech_code",
                F.coalesce(fuel_map[F.col("fuel_code")], F.lit("Other")).alias("fuel"),
                F.col("kwh").cast("double").alias("kwh"))
        .filter("trading_date IS NOT NULL AND kwh IS NOT NULL")
        .dropDuplicates(["trading_date", "trading_period", "poc_code", "gen_code"]))
gen = save(gen, "generation_hh")
fuels = sorted(r.fuel for r in gen.select("fuel").distinct().collect())
ele_plants = sorted(r.gen_code for r in gen.filter("fuel_code = 'ELE'").select("gen_code").distinct().collect())
dq += [("generation_hh", "rows_clean", gen.count()),
       ("generation_hh", "fuels_standardised", ", ".join(fuels)),
       ("generation_hh", "ELE_plants_check", ", ".join(ele_plants))]

# ---------- 3. HYDRO STORAGE (daily, per lake, Mm3 -> GWh) ----------
h = (spark.table(f"{B}.hydro_lake_storage")
     .select(F.regexp_extract("source_file", r"/([NS]I)_[A-Z]{3}_Storage", 1).alias("island"),
             F.regexp_extract("source_file", r"/[NS]I_([A-Z]{3})_Storage", 1).alias("site_code"),
             F.to_date("date").alias("date"),
             F.col("lake_level_m").cast("double").alias("lake_level_m"),
             F.col("active_storage_mm").cast("double").alias("storage_mm3"),
             F.col("active_contingent_storage_mm").cast("double").alias("contingent_mm3"),
             F.col("qualitycode").cast("int").alias("quality_code"))
     .filter("date IS NOT NULL AND date <= '2025-12-31'")
     .dropDuplicates(["site_code", "date"]))
w = W.partitionBy("site_code").orderBy("date").rowsBetween(W.unboundedPreceding, 0)
h = (h.withColumn("is_imputed", F.col("storage_mm3").isNull())
      .withColumn("storage_mm3", F.coalesce("storage_mm3", F.last("storage_mm3", True).over(w))))

cap = (spark.table(f"{B}.hydro_storage_capacity")
       .select(F.col("sitecode").alias("cap_site"), F.to_date("date").alias("date"),
               F.col("plantgroup").alias("scheme"),
               F.col("activestoragecapacityscheme_millioncubicmeters").cast("double").alias("cap_mm3"),
               F.col("activestoragecapacityscheme_gigawatthours").cast("double").alias("cap_gwh"))
       .groupBy("cap_site", "date")
       .agg(F.first("scheme").alias("scheme"), F.max("cap_mm3").alias("cap_mm3"), F.max("cap_gwh").alias("cap_gwh")))

hydro = (h.withColumn("cap_site", F.when(F.col("site_code") == "STK", "WTK").otherwise(F.col("site_code")))  # code mismatch fix
          .join(cap, ["cap_site", "date"], "left")
          # Waitaki-scheme capacity series ends 2025-04-29: carry last known factor forward (flagged)
          .withColumn("factor_imputed", F.col("cap_mm3").isNull() & F.last("cap_mm3", True).over(w).isNotNull())
          .withColumn("scheme",  F.coalesce("scheme",  F.last("scheme",  True).over(w)))
          .withColumn("cap_mm3", F.coalesce("cap_mm3", F.last("cap_mm3", True).over(w)))
          .withColumn("cap_gwh", F.coalesce("cap_gwh", F.last("cap_gwh", True).over(w)))
          .withColumn("gwh_per_mm3", F.when(F.col("cap_mm3") > 0, F.col("cap_gwh") / F.col("cap_mm3")))
          .withColumn("storage_gwh", F.col("storage_mm3") * F.col("gwh_per_mm3"))
          .withColumn("pct_full", F.when(F.col("cap_mm3") > 0, F.col("storage_mm3") / F.col("cap_mm3")))
          .drop("cap_site"))
hydro = save(hydro, "hydro_storage_daily")
recent = hydro.filter("date >= '2018-01-01'")
dq += [("hydro_storage_daily", "rows_2018_on", recent.count()),
       ("hydro_storage_daily", "imputed_storage_values_2018_on", recent.filter("is_imputed").count()),
       ("hydro_storage_daily", "imputed_factor_days_2018_on", recent.filter("factor_imputed").count()),
       ("hydro_storage_daily", "lakes_without_gwh_factor",
        ", ".join(sorted(r.site_code for r in recent.filter("gwh_per_mm3 IS NULL").select("site_code").distinct().collect())))]

# ---------- 4. DATA-QUALITY LOG ----------
dq_df = (spark.createDataFrame([(t, c, str(v)) for t, c, v in dq], "table_name string, check_name string, value string")
              .withColumn("run_at", F.current_timestamp()))
dq_df.write.mode("append").saveAsTable(f"{S}.dq_log")
display(dq_df)

# COMMAND ----------

display(spark.sql("""
  SELECT site_code,
         COUNT(*)                                        AS days_2018_on,
         SUM(CASE WHEN gwh_per_mm3 IS NULL THEN 1 END)   AS days_no_factor,
         MIN(CASE WHEN gwh_per_mm3 IS NULL THEN date END) AS first_gap,
         MAX(CASE WHEN gwh_per_mm3 IS NULL THEN date END) AS last_gap
  FROM workspace.silver.hydro_storage_daily
  WHERE date >= '2018-01-01'
  GROUP BY site_code
  HAVING days_no_factor > 0
  ORDER BY site_code
"""))

# COMMAND ----------

display(spark.sql("""
WITH nat AS (
  SELECT date,
         SUM(storage_gwh) AS storage_gwh,
         SUM(cap_gwh)     AS capacity_gwh,
         COUNT(storage_gwh) AS lakes
  FROM workspace.silver.hydro_storage_daily
  WHERE gwh_per_mm3 IS NOT NULL
  GROUP BY date
),
hist AS (
  SELECT month(date) AS m, day(date) AS d, AVG(storage_gwh) AS mean_gwh, COUNT(*) AS years
  FROM nat
  WHERE year(date) BETWEEN 1990 AND 2024 AND lakes = 22
  GROUP BY month(date), day(date)
)
SELECT n.date, n.lakes,
       ROUND(n.storage_gwh)                    AS storage_gwh,
       ROUND(n.capacity_gwh)                   AS capacity_gwh,
       ROUND(100 * n.storage_gwh / n.capacity_gwh) AS pct_of_full,
       ROUND(100 * n.storage_gwh / h.mean_gwh)     AS pct_of_mean,
       h.years                                  AS years_in_mean
FROM nat n JOIN hist h ON month(n.date) = h.m AND day(n.date) = h.d
WHERE n.date IN ('2025-04-22', '2025-12-02', '2024-08-15')
ORDER BY n.date
"""))