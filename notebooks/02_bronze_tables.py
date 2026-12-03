# Databricks notebook source
# 02_bronze_tables
# Raw CSV files (bronze volume) -> bronze Delta tables.
# Bronze = data as received: all columns kept as strings, names standardised,
# plus lineage columns (source_file, ingested_at). Typing/cleaning happens in silver.

import re
from pyspark.sql import functions as F

VOL = "/Volumes/workspace/bronze/raw_files"

def clean_name(c):
    """'Active storage (Mm³)' -> 'active_storage_mm', 'Trading_date' -> 'trading_date'"""
    return re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")

def load_bronze(path_pattern, table):
    df = (spark.read
          .option("header", True)
          .option("inferSchema", False)      # keep raw: everything as string
          .csv(f"{VOL}/{path_pattern}")
          .withColumn("source_file", F.col("_metadata.file_path"))
          .withColumn("ingested_at", F.current_timestamp()))
    df = df.toDF(*[clean_name(c) for c in df.columns])
    (df.write.mode("overwrite")
       .option("overwriteSchema", True)
       .saveAsTable(f"workspace.bronze.{table}"))
    n = spark.table(f"workspace.bronze.{table}").count()
    print(f"{table:<28} {n:>12,} rows")

load_bronze("emi_prices/*.csv",                                   "emi_prices")
load_bronze("generation/*.csv",                                   "generation")
load_bronze("hydro_storage/*I_*_Storage_*.csv",                   "hydro_lake_storage")
load_bronze("hydro_storage/EnergyStorageCapacity_DerivedForScheme.csv", "hydro_storage_capacity")
load_bronze("hydro_storage/FileIndex_Storage.csv",                "hydro_lake_index")
load_bronze("hydro_storage/InfrastructureAndHydroConstraintAttributes.csv", "hydro_infrastructure")

# COMMAND ----------

# Bronze quality check: columns + number of source files per table
for t in ["emi_prices", "generation", "hydro_lake_storage", "hydro_storage_capacity"]:
    df = spark.table(f"workspace.bronze.{t}")
    files = df.select("source_file").distinct().count()
    cols = [c for c in df.columns if not c.startswith("tp")]  # hide tp1..tp50
    print(f"\n{t}  |  files: {files}")
    print("  columns:", cols)

# COMMAND ----------

from pyspark.sql import functions as F

lakes = (spark.table("workspace.bronze.hydro_lake_storage")
         .withColumn("site_code", F.regexp_extract("source_file", r"/[NS]I_([A-Z]{3})_Storage", 1))
         .withColumn("d", F.to_date("date"))
         .filter("d >= '2018-01-01'")
         .groupBy("site_code")
         .agg(F.min("d").alias("first"), F.max("d").alias("last"),
              F.countDistinct("d").alias("days"),
              F.sum(F.col("active_storage_mm").isNull().cast("int")).alias("null_storage")))

cap_sites = (spark.table("workspace.bronze.hydro_storage_capacity")
             .filter("date >= '2018-01-01'")
             .groupBy(F.col("sitecode").alias("site_code"))
             .agg(F.max(F.col("activestoragecapacityscheme_gigawatthours").cast("double")).alias("max_cap_gwh")))

display(lakes.join(cap_sites, "site_code", "full_outer").orderBy("site_code"))