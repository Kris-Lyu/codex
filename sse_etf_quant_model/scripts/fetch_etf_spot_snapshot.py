from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch current all-ETF spot snapshot from AkShare/Eastmoney.")
    parser.add_argument("--output", default="reports/monitor/etf_spot_snapshot.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import akshare as ak
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install akshare first: pip install akshare") from exc
    snapshot = ak.fund_etf_spot_em()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(out, index=False)
    print(f"Saved ETF spot snapshot: {out}")
    print(snapshot.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

