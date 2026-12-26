"""Path-confined dataset discovery and tabular preview helpers for data/."""

from datetime import datetime, timezone
import os
from typing import Any

import pandas as pd

from data_agent.config import DATA_DIR


RESOLVED_DATA_DIR = os.path.realpath(str(DATA_DIR))
SUPPORTED_EXTENSIONS = {".csv", ".json", ".parquet"}


def resolve_safe_data_path(relative_path: str) -> str:
    """Resolve a path strictly inside the project's data/ directory."""
    cleaned = (relative_path or "").strip().lstrip("/\\")
    if cleaned.startswith("data/") or cleaned.startswith("data\\"):
        cleaned = cleaned[5:]
    candidate = os.path.realpath(os.path.join(RESOLVED_DATA_DIR, cleaned))
    if candidate != RESOLVED_DATA_DIR and not candidate.startswith(RESOLVED_DATA_DIR + os.sep):
        raise ValueError("Path must remain inside the data/ directory.")
    return candidate


def list_data_files() -> list[dict[str, Any]]:
    """List all dataset files under data/ with metadata."""
    if not os.path.exists(RESOLVED_DATA_DIR):
        return []

    items: list[dict[str, Any]] = []
    for root, _, files in os.walk(RESOLVED_DATA_DIR):
        for filename in sorted(files):
            full_path = os.path.join(root, filename)
            rel_path = os.path.relpath(full_path, RESOLVED_DATA_DIR).replace("\\", "/")
            ext = os.path.splitext(filename)[1].lower()
            stat = os.stat(full_path)
            items.append(
                {
                    "name": filename,
                    "path": rel_path,
                    "project_relative_path": f"data/{rel_path}",
                    "format": ext.lstrip(".") or "unknown",
                    "previewable": ext in SUPPORTED_EXTENSIONS,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )

    items.sort(key=lambda item: item["path"])
    return items


def preview_data_file(relative_path: str, limit: int = 100) -> dict[str, Any]:
    """Read and return a tabular preview of a CSV, JSON, or Parquet file under data/."""
    full_path = resolve_safe_data_path(relative_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Dataset file not found: {relative_path}")

    ext = os.path.splitext(full_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported preview format: {ext}")

    if ext == ".csv":
        df = pd.read_csv(full_path)
    elif ext == ".json":
        try:
            df = pd.read_json(full_path, lines=True)
        except ValueError:
            df = pd.read_json(full_path)
    else:
        df = pd.read_parquet(full_path)

    total_rows = int(len(df))
    bounded_limit = max(1, min(limit, 500))
    head_df = df.head(bounded_limit)
    columns = [str(col) for col in head_df.columns]
    rows = [
        [
            None
            if pd.isna(val)
            else val.item()
            if hasattr(val, "item")
            else val
            if isinstance(val, (int, float, bool, str))
            else str(val)
            for val in row
        ]
        for row in head_df.itertuples(index=False, name=None)
    ]

    return {
        "path": os.path.relpath(full_path, RESOLVED_DATA_DIR).replace("\\", "/"),
        "project_relative_path": "data/"
        + os.path.relpath(full_path, RESOLVED_DATA_DIR).replace("\\", "/"),
        "format": ext.lstrip("."),
        "total_rows": total_rows,
        "columns": columns,
        "rows": rows,
        "truncated": total_rows > bounded_limit,
    }
