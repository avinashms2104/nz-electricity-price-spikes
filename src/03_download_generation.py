"""
Download EMI generation output by plant (monthly CSVs, kWh per trading period).
Source: https://www.emi.ea.govt.nz/Wholesale/Datasets/Generation/Generation_MD
Saves to data/raw/generation/. Skips files already downloaded.
"""
from pathlib import Path
import time
import requests

BASE_URL = ("https://www.emi.ea.govt.nz/Wholesale/Datasets/Generation/"
            "Generation_MD/{ym}_Generation_MD.csv")
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "generation"
START = (2018, 1)
END = (2026, 10)


def months(start, end):
    y, m = start
    while (y, m) <= end:
        yield f"{y}{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok, skipped, failed = 0, 0, []
    for ym in months(START, END):
        out_file = OUT_DIR / f"{ym}_Generation_MD.csv"
        if out_file.exists() and out_file.stat().st_size > 0:
            skipped += 1
            continue
        try:
            r = requests.get(BASE_URL.format(ym=ym), timeout=120)
            r.raise_for_status()
            out_file.write_bytes(r.content)
            ok += 1
            print(f"OK   {ym}  {len(r.content)/1e6:.1f} MB")
        except Exception as e:
            failed.append(ym)
            print(f"FAIL {ym}  {e}")
        time.sleep(1)
    print(f"\nDownloaded: {ok} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()