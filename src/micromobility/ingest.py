from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .common import ensure_dirs, load_config, path_from_config
from .synthetic import generate_sources


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _read_source(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    return pd.read_csv(path)


def _read_with_retry(path: Path, max_attempts: int, backoff_seconds: float) -> tuple[pd.DataFrame, int]:
    errors: list[Exception] = []
    for attempt in range(1, max_attempts + 1):
        try:
            return _read_source(path), attempt
        except Exception as exc:  # noqa: BLE001 - retry policy belongs to ingestion
            errors.append(exc)
            if attempt < max_attempts:
                time.sleep(backoff_seconds * attempt)
    raise RuntimeError(f"Source failed after {max_attempts} attempts: {path.name}; last error={errors[-1]!r}")


def _key_columns(name: str) -> list[str]:
    return {
        "trips.csv": ["date", "district"],
        "weather.csv": ["date"],
        "station_status.csv": ["date", "district"],
        "event_logs.jsonl": ["event_id"],
    }[name]


def ingest_sources(config: dict | None = None) -> pd.DataFrame:
    """Incrementally merge sources into raw tables and append a load journal.

    Keys are deduplicated on every run, making the operation idempotent. A bad
    source is logged and does not prevent independent sources from loading.
    """
    config = config or load_config()
    ensure_dirs(config)
    generate_sources(config)
    source_dir = path_from_config(config, "source")
    raw_dir = path_from_config(config, "raw")
    log_path = raw_dir / "load_log.csv"
    log_rows: list[dict] = []
    previous_log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()


    for source_path in sorted(source_dir.iterdir()):
        if source_path.suffix not in {".csv", ".jsonl"}:
            continue
        started = datetime.now(timezone.utc).isoformat()
        row = {
            "started_at": started,
            "source": source_path.name,
            "source_hash": _file_hash(source_path),
            "status": "success",
            "rows_seen": 0,
            "rows_added": 0,
            "attempts": 0,
            "error": "",
        }
        try:
            raw_path = raw_dir / f"{source_path.stem}.csv"
            successful = previous_log[(previous_log.source == source_path.name) & previous_log.status.isin(['success','unchanged'])] if len(previous_log) else pd.DataFrame()
            if len(successful) and raw_path.exists() and successful.iloc[-1].source_hash == row['source_hash']:
                row['status'] = 'unchanged'
                log_rows.append(row)
                continue
            incoming, attempts = _read_with_retry(
                source_path,
                int(config.get("ingest", {}).get("max_attempts", 3)),
                float(config.get("ingest", {}).get("backoff_seconds", 0.05)),
            )
            row["attempts"] = attempts
            row["rows_seen"] = len(incoming)
            keys = _key_columns(source_path.name)
            raw_path = raw_dir / f"{source_path.stem}.csv"
            existing = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame(columns=incoming.columns)
            combined = incoming.copy() if existing.empty else pd.concat([existing, incoming], ignore_index=True)
            before = len(combined)
            combined = combined.drop_duplicates(subset=keys, keep="last").sort_values(keys).reset_index(drop=True)
            row["rows_added"] = max(0, len(combined) - len(existing.drop_duplicates(subset=keys)))
            combined.to_csv(raw_path, index=False)
        except Exception as exc:  # noqa: BLE001 - source isolation is intentional
            row["status"] = "error"
            row["attempts"] = row["attempts"] or int(config.get("ingest", {}).get("max_attempts", 3))
            row["error"] = repr(exc)
        log_rows.append(row)

    log_df = pd.DataFrame(log_rows)
    if log_path.exists():
        previous = pd.read_csv(log_path)
        log_df = pd.concat([previous, log_df], ignore_index=True)
    log_df.to_csv(log_path, index=False)
    return log_df.tail(len(log_rows))


if __name__ == "__main__":
    print(ingest_sources().to_string(index=False))
