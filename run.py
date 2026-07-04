"""Deterministic batch job for generating a rolling-mean trading signal."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml


LOGGER = logging.getLogger("mlops_task")
REQUIRED_CONFIG_FIELDS = ("seed", "window", "version")


class ValidationError(ValueError):
    """Raised when an input does not satisfy the job contract."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a close-vs-rolling-mean signal and write metrics."
    )
    parser.add_argument("--input", required=True, help="Path to the input CSV")
    parser.add_argument("--config", required=True, help="Path to the YAML config")
    parser.add_argument("--output", required=True, help="Path for metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for the detailed log")
    return parser.parse_args()


def configure_logging(log_file: Path) -> None:
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers: list[logging.Handler] = [
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ]
    except OSError as exc:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            force=True,
        )
        raise ValidationError(f"Cannot create log file '{log_file}': {exc}") from exc

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise ValidationError(f"Config file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValidationError(f"Unable to read valid YAML config '{config_path}': {exc}") from exc

    if not isinstance(config, Mapping):
        raise ValidationError("Config must be a YAML mapping")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ValidationError(f"Config is missing required field(s): {', '.join(missing)}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationError("Config field 'seed' must be an integer")
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValidationError("Config field 'window' must be a positive integer")
    if not isinstance(version, str) or not version.strip():
        raise ValidationError("Config field 'version' must be a non-empty string")

    validated = {"seed": seed, "window": window, "version": version.strip()}
    LOGGER.info(
        "Config loaded and validated: seed=%s window=%s version=%s",
        validated["seed"],
        validated["window"],
        validated["version"],
    )
    return validated


def _unwrap_single_column_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Handle the provided dataset, whose complete CSV records are quoted."""
    if len(frame.columns) != 1 or "," not in str(frame.columns[0]):
        return frame

    columns = [name.strip() for name in str(frame.columns[0]).split(",")]
    expanded = frame.iloc[:, 0].astype("string").str.split(",", expand=True)
    if expanded.shape[1] != len(columns):
        raise ValidationError("Invalid CSV format: inconsistent wrapped row widths")

    expanded.columns = columns
    LOGGER.info("Detected and normalized fully quoted CSV records")
    return expanded


def load_dataset(input_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise ValidationError(f"Input file not found: {input_path}")
    if input_path.stat().st_size == 0:
        raise ValidationError(f"Input file is empty: {input_path}")

    try:
        frame = pd.read_csv(input_path)
    except pd.errors.EmptyDataError as exc:
        raise ValidationError(f"Input file is empty: {input_path}") from exc
    except (pd.errors.ParserError, UnicodeError, OSError) as exc:
        raise ValidationError(f"Invalid CSV file '{input_path}': {exc}") from exc

    if frame.empty:
        raise ValidationError(f"Input CSV contains no data rows: {input_path}")

    frame = _unwrap_single_column_csv(frame)
    frame.columns = [str(column).strip() for column in frame.columns]
    if "close" not in frame.columns:
        raise ValidationError("Input CSV is missing required column: close")

    close = pd.to_numeric(frame["close"], errors="coerce")
    invalid_close = close.isna() | ~np.isfinite(close)
    if invalid_close.any():
        invalid_count = int(invalid_close.sum())
        raise ValidationError(
            f"Column 'close' contains {invalid_count} missing or non-numeric value(s)"
        )

    frame = frame.copy()
    frame["close"] = close.astype(float)
    LOGGER.info("Rows loaded: %d", len(frame))
    return frame


def process(frame: pd.DataFrame, window: int) -> float:
    if window > len(frame):
        raise ValidationError(
            f"Config window ({window}) exceeds rows available ({len(frame)})"
        )

    LOGGER.info("Computing rolling mean: window=%d min_periods=%d", window, window)
    rolling_mean = frame["close"].rolling(window=window, min_periods=window).mean()

    # The first window-1 rows have no full rolling window and are deliberately
    # excluded from the signal-rate denominator.
    valid_rows = rolling_mean.notna()
    LOGGER.info(
        "Generating binary signal for %d eligible rows; excluded_initial_rows=%d",
        int(valid_rows.sum()),
        int((~valid_rows).sum()),
    )
    signal = (frame.loc[valid_rows, "close"] > rolling_mean.loc[valid_rows]).astype(int)
    return float(signal.mean())


def write_metrics(output_path: Path, metrics: Mapping[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
            handle.write("\n")
        os.replace(temporary_path, output_path)
    except OSError as exc:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise ValidationError(f"Cannot write metrics file '{output_path}': {exc}") from exc


def best_effort_version(config_path: Path) -> str:
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if isinstance(config, Mapping) and isinstance(config.get("version"), str):
            return config["version"]
    except Exception:  # The original error is reported by the normal validation path.
        pass
    return "unknown"


def run_job(args: argparse.Namespace) -> int:
    started_at = time.perf_counter()
    config_path = Path(args.config)
    output_path = Path(args.output)
    version = best_effort_version(config_path)

    try:
        configure_logging(Path(args.log_file))
        LOGGER.info("Job start")

        config = load_config(config_path)
        version = config["version"]
        np.random.seed(config["seed"])
        LOGGER.info("Random seed set: %d", config["seed"])

        frame = load_dataset(Path(args.input))
        signal_rate = process(frame, config["window"])
        latency_ms = int(round((time.perf_counter() - started_at) * 1000))

        metrics = {
            "version": version,
            "rows_processed": len(frame),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }
        write_metrics(output_path, metrics)
        LOGGER.info("Metrics summary: %s", json.dumps(metrics, sort_keys=True))
        LOGGER.info("Job end: status=success")
        print(json.dumps(metrics))
        return 0
    except Exception as exc:
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(output_path, error_metrics)
        except Exception as output_exc:
            LOGGER.exception("Failed to write error metrics: %s", output_exc)
        LOGGER.exception("Job failed: %s", exc)
        LOGGER.info("Job end: status=error")
        print(json.dumps(error_metrics))
        return 1


def main() -> int:
    return run_job(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
