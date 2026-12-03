# Databricks notebook source
# 01_ingest_raw_files
# Downloads raw source files from the Electricity Authority (EMI) into the bronze volume.
# Idempotent: files already in the volume are skipped. Every download is logged.

import os, time, requests
from datetime import datetime, timezone

VOLUME = "/Volumes/workspace/bronze/raw_files"
EMI = "https://www.emi.ea.govt.nz"
HMD = EMI + "/Environment/Datasets/HydrologicalModellingDataset"
START, END = (2018, 1), (2026, 10)

def months(start, end):
    y, m = start
    while (y, m) <= end:
        yield f"{y}{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1

LAKES = [
    "NI_ARA_Storage_LakeAratiatia", "NI_ARI_Storage_LakeArapuni", "NI_ATI_Storage_LakeAtiamuri",
    "NI_KPO_Storage_LakeKarapiro", "NI_MTI_Storage_LakeMaraetai", "NI_OHK_Storage_LakeOhakuri",
    "NI_TPO_Storage_LakeTaupo", "NI_WKA_Storage_LakeWaikaremoana", "NI_WKM_Storage_LakeWhakamaru",
    "NI_WPA_Storage_LakeWaipapa", "SI_AVI_Storage_LakeAviemore", "SI_BEN_Storage_LakeBenmore",
    "SI_CYD_Storage_LakeDunstan", "SI_HWE_Storage_LakeHawea", "SI_MAN_Storage_LakeManapouri",
    "SI_OHA_Storage_LakeOhau", "SI_PKI_Storage_LakePukaki", "SI_ROX_Storage_LakeRoxburgh",
    "SI_RTH_Storage_LakeRuataniwha", "SI_STK_Storage_LakeWaitaki", "SI_TAU_Storage_LakeTeAnau",
    "SI_TKA_Storage_LakeTekapo", "SI_WAN_Storage_LakeWanaka", "SI_WPU_Storage_LakeWakatipu",
]

# Each job: (subfolder, saved file name, [candidate URLs tried in order])
jobs = []
for ym in months(START, END):
    p = f"{EMI}/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/ByMonth/{ym}_FinalEnergyPrices"
    jobs.append(("emi_prices", f"{ym}_FinalEnergyPrices.csv", [p + ".csv", p + "_incomplete.csv"]))
    jobs.append(("generation", f"{ym}_Generation_MD.csv",
                 [f"{EMI}/Wholesale/Datasets/Generation/Generation_MD/{ym}_Generation_MD.csv"]))
for name in ["FileIndex_Storage"] + LAKES:
    jobs.append(("hydro_storage", f"{name}.csv",
                 [f"{HMD}/3_StorageAndSpill_20251231/3.1_Storage/{name}.csv"]))
infra = f"{HMD}/1_InfrastructureAndHydroConstraintAttributes"
jobs.append(("hydro_storage", "EnergyStorageCapacity_DerivedForScheme.csv",
             [f"{infra}/DerivedSeriesForStorageCapacityAndSpecificEnergy/20251231_EnergyStorageCapacity(DerivedForScheme).csv"]))
jobs.append(("hydro_storage", "InfrastructureAndHydroConstraintAttributes.csv",
             [f"{infra}/20251231_InfrastructureAndHydroConstraintAttributes.csv"]))

log, ok, skipped, failed = [], 0, 0, []
for sub, fname, urls in jobs:
    folder = f"{VOLUME}/{sub}"
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{fname}"
    if os.path.exists(path) and os.path.getsize(path) > 0:
        skipped += 1
        continue
    for url in urls:
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200:
                with open(path, "wb") as f:
                    f.write(r.content)
                log.append((sub, fname, url, len(r.content), datetime.now(timezone.utc)))
                ok += 1
                break
        except Exception as e:
            print("ERROR", fname, e)
        time.sleep(0.5)
    else:
        failed.append(fname)

if log:
    (spark.createDataFrame(log, "dataset string, file_name string, source_url string, bytes long, ingested_at timestamp")
          .write.mode("append").saveAsTable("workspace.bronze.ingest_log"))

print(f"Downloaded: {ok} | Skipped: {skipped} | Failed: {failed}")