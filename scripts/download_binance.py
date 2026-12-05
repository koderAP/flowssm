"""Download free public Binance aggTrades dumps from data.binance.vision."""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path


def download_period(symbol: str, period: str, freq: str, market: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{symbol}-aggTrades-{period}"
    csv_path = out_dir / f"{stem}.csv"
    if csv_path.exists():
        print(f"[skip] {csv_path} already exists")
        return csv_path

    if market == "spot":
        base = f"https://data.binance.vision/data/spot/{freq}/aggTrades/{symbol}"
    else:
        base = f"https://data.binance.vision/data/futures/um/{freq}/aggTrades/{symbol}"

    url = f"{base}/{stem}.zip"
    zip_path = out_dir / f"{stem}.zip"
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    zip_path.unlink(missing_ok=True)
    print(f"[extracted] {csv_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Binance public aggTrades CSVs.")
    parser.add_argument("--symbols", nargs="+", required=True, help="e.g. BTCUSDT ETHUSDT SOLUSDT")
    parser.add_argument("--months", nargs="*", default=[], help="YYYY-MM, e.g. 2025-01")
    parser.add_argument("--dates", nargs="*", default=[], help="YYYY-MM-DD, e.g. 2025-01-15")
    parser.add_argument("--market", choices=["spot", "um"], default="um", help="spot or USD-M futures (um)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    if not args.months and not args.dates:
        parser.error("Provide at least one --months or --dates entry.")

    for sym in args.symbols:
        for month in args.months:
            download_period(sym.upper(), month, "monthly", args.market, args.out_dir)
        for dt in args.dates:
            download_period(sym.upper(), dt, "daily", args.market, args.out_dir)


if __name__ == "__main__":
    main()
