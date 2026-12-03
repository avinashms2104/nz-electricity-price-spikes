"""
Download daily hydro lake storage (Hydrological Modelling Dataset, to 31 Dec 2025)
from the Electricity Authority EMI site.
Source: https://www.emi.ea.govt.nz/Environment/Datasets/HydrologicalModellingDataset/3_StorageAndSpill_20251231/3.1_Storage
Saves to data/raw/hydro_storage/. Skips files already downloaded.
"""
from pathlib import Path
import time
import requests

BASE_URL = ("https://www.emi.ea.govt.nz/Environment/Datasets/HydrologicalModellingDataset/"
            "3_StorageAndSpill_20251231/3.1_Storage/{name}")
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "hydro_storage"

LAKES = [
    "NI_ARA_Storage_LakeAratiatia", "NI_ARI_Storage_LakeArapuni",
    "NI_ATI_Storage_LakeAtiamuri", "NI_KPO_Storage_LakeKarapiro",
    "NI_MTI_Storage_LakeMaraetai", "NI_OHK_Storage_LakeOhakuri",
    "NI_TPO_Storage_LakeTaupo", "NI_WKA_Storage_LakeWaikaremoana",
    "NI_WKM_Storage_LakeWhakamaru", "NI_WPA_Storage_LakeWaipapa",
    "SI_AVI_Storage_LakeAviemore", "SI_BEN_Storage_LakeBenmore",
    "SI_CYD_Storage_LakeDunstan", "SI_HWE_Storage_LakeHawea",
    "SI_MAN_Storage_LakeManapouri", "SI_OHA_Storage_LakeOhau",
    "SI_PKI_Storage_LakePukaki", "SI_ROX_Storage_LakeRoxburgh",
    "SI_RTH_Storage_LakeRuataniwha", "SI_STK_Storage_LakeWaitaki",
    "SI_TAU_Storage_LakeTeAnau", "SI_TKA_Storage_LakeTekapo",
    "SI_WAN_Storage_LakeWanaka", "SI_WPU_Storage_LakeWakatipu",
]
FILES = ["FileIndex_Storage.csv"] + [f"{lake}.csv" for lake in LAKES]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok, skipped, failed = 0, 0, []
    for name in FILES:
        out_file = OUT_DIR / name
        if out_file.exists() and out_file.stat().st_size > 0:
            skipped += 1
            continue
        try:
            r = requests.get(BASE_URL.format(name=name), timeout=120)
            r.raise_for_status()
            out_file.write_bytes(r.content)
            ok += 1
            print(f"OK   {name}  {len(r.content)/1e3:.0f} KB")
        except Exception as e:
            failed.append(name)
            print(f"FAIL {name}  {e}")
        time.sleep(1)
    print(f"\nDownloaded: {ok} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()