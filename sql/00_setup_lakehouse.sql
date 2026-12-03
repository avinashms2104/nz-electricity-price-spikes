-- 00_setup_lakehouse.sql
-- Creates the medallion layers and the raw-file volume in Databricks (Unity Catalog).
CREATE SCHEMA IF NOT EXISTS workspace.bronze;
CREATE SCHEMA IF NOT EXISTS workspace.silver;
CREATE SCHEMA IF NOT EXISTS workspace.gold;
CREATE VOLUME IF NOT EXISTS workspace.bronze.raw_files;