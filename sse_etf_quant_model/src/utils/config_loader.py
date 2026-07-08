from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal runtimes
    yaml = None


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"", "null", "None", "~"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """Small YAML subset parser for this project's config templates."""
    raw_lines = [_strip_comment(line).rstrip() for line in text.splitlines()]
    lines = [(len(line) - len(line.lstrip(" ")), line.lstrip(" ")) for line in raw_lines if line.strip()]

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        if index >= len(lines):
            return {}, index
        is_list = lines[index][0] == indent and lines[index][1].startswith("- ")
        if is_list:
            items: list[Any] = []
            while index < len(lines) and lines[index][0] == indent and lines[index][1].startswith("- "):
                content = lines[index][1][2:].strip()
                index += 1
                if not content:
                    value, index = parse_block(index, indent + 2)
                    items.append(value)
                elif ":" in content:
                    key, raw_value = content.split(":", 1)
                    item: dict[str, Any] = {key.strip(): _parse_scalar(raw_value)}
                    if index < len(lines) and lines[index][0] > indent:
                        child, index = parse_block(index, lines[index][0])
                        if isinstance(child, dict):
                            item.update(child)
                    items.append(item)
                else:
                    items.append(_parse_scalar(content))
            return items, index

        data: dict[str, Any] = {}
        while index < len(lines) and lines[index][0] == indent and not lines[index][1].startswith("- "):
            content = lines[index][1]
            key, raw_value = content.split(":", 1)
            key = key.strip()
            raw_value = raw_value.strip()
            index += 1
            if raw_value:
                data[key] = _parse_scalar(raw_value)
            elif index < len(lines) and lines[index][0] > indent:
                data[key], index = parse_block(index, lines[index][0])
            else:
                data[key] = None
        return data, index

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError("YAML root must be a mapping.")
    return parsed


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    data = (yaml.safe_load(text) if yaml else _simple_yaml_load(text)) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {config_path}")
    return data


def load_configs(
    model_config: str | Path = "config/model_config.yaml",
    etf_pool: str | Path = "config/etf_pool.yaml",
    benchmark: str | Path = "config/benchmark.yaml",
    feature_config: str | Path = "config/feature_config.yaml",
    backtest_config: str | Path = "config/backtest_config.yaml",
    data_config: str | Path = "config/data_config.yaml",
) -> dict[str, dict[str, Any]]:
    """Load all project configs with stable keys."""
    return {
        "model": load_yaml(model_config),
        "etf_pool": load_yaml(etf_pool),
        "benchmark": load_yaml(benchmark),
        "feature": load_yaml(feature_config),
        "backtest": load_yaml(backtest_config),
        "data": load_yaml(data_config),
    }


def active_etf_codes(etf_pool_config: dict[str, Any]) -> list[str]:
    """Return active ETF codes from etf_pool.yaml."""
    return [
        str(item["code"])
        for item in etf_pool_config.get("etf_pool", [])
        if bool(item.get("is_active", True))
    ]


def benchmark_codes(benchmark_config: dict[str, Any]) -> list[str]:
    """Return benchmark codes implied by benchmark_mode."""
    benchmarks = benchmark_config.get("benchmarks", {})
    primary = str(benchmarks.get("primary", "")).strip()
    alternatives = [str(x) for x in benchmarks.get("alternatives", [])]
    mode = benchmark_config.get("benchmark_mode", "single")
    codes = [primary] if primary else []
    if mode == "multi":
        codes.extend(alternatives)
    return list(dict.fromkeys([code for code in codes if code]))


def etf_metadata_frame(etf_pool_config: dict[str, Any]):
    """Return ETF metadata as a pandas DataFrame without importing pandas globally."""
    import pandas as pd

    return pd.DataFrame(etf_pool_config.get("etf_pool", []))
