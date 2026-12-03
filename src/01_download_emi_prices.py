"""
Download EMI final energy prices (monthly CSVs) from the Electricity Authority.
Source: https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/ByMonth
Saves to data/raw/emi_prices/. Skips files already downloaded.
"""
from pathlib import Path
import time
import requests

BASE_URL = ("https://www.emi.ea.govt.nz/Wholesale/Datasets/"
            "DispatchAndPricing/FinalEnergyPrices/ByMonth/{ym}_FinalEnergyPrices.csv")
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "emi_prices"
START = (2018, 1)
END = (2026, 10)   # latest full month published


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
        out_file = OUT_DIR / f"{ym}_FinalEnergyPrices.csv"
        if out_file.exists() and out_file.stat().st_size > 0:
            skipped += 1
            continue

        url = BASE_URL.format(ym=ym)
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            out_file.write_bytes(r.content)
            ok += 1
            print(f"OK   {ym}  {len(r.content)/1e6:.1f} MB")
        except Exception as e:
            failed.append(ym)
            print(f"FAIL {ym}  {e}")
        time.sleep(1)  # be polite to the server

    print(f"\nDownloaded: {ok} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()
