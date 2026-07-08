from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - used in minimal runtimes
    plt = None


def save_nav_chart(backtest: pd.DataFrame, path: str | Path) -> Path:
    """Save a simple portfolio-vs-benchmark NAV chart."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if plt is None:
        fallback = path.with_suffix(".txt")
        fallback.write_text("matplotlib is not installed; NAV chart was skipped.\n", encoding="utf-8")
        return fallback
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pd.to_datetime(backtest["date"]), backtest["portfolio_value"], label="Portfolio")
    ax.plot(pd.to_datetime(backtest["date"]), backtest["benchmark_value"], label="Benchmark")
    ax.set_title("Backtest NAV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
