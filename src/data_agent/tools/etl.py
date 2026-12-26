"""HTTP JSON extraction and Pandas transformation execution helpers."""

import os
from pathlib import Path
import pandas as pd
import requests

from data_agent.config import PROJECT_ROOT


class ETLTools:
    """Extraction and transformation helpers for the ETL Analyst agent and UI."""

    def __init__(self, project_root: Path | str | None = None):
        self.project_root = os.path.abspath(str(project_root or PROJECT_ROOT))

    def _resolve_input_path(self, file_path: str) -> str:
        if os.path.isabs(file_path) or os.path.exists(file_path):
            return file_path
        return os.path.join(self.project_root, file_path)

    def extract_load(self, url: str, output_folder: str, format: str) -> str:
        """Extract data from an HTTP JSON API endpoint and save it into output_folder."""
        fmt = (format or "csv").strip().lower()
        target_folder = (
            output_folder
            if os.path.isabs(output_folder)
            else os.path.join(self.project_root, output_folder)
        )

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            filename = os.path.join(target_folder, f"extracted_data.{fmt}")
            os.makedirs(target_folder, exist_ok=True)

            if isinstance(data, dict) and isinstance(data.get("results"), list):
                payload = data["results"]
            else:
                payload = data

            df = pd.json_normalize(payload)

            if fmt == "csv":
                df.to_csv(filename, index=False)
            elif fmt == "json":
                df.to_json(filename, orient="records", lines=True)
            elif fmt == "parquet":
                df.to_parquet(filename, index=False)
            else:
                return f"Unsupported format: {format}"

            return (
                f"Data successfully extracted and saved to {filename} "
                f"({len(df)} rows, {len(df.columns)} columns)"
            )
        except requests.exceptions.RequestException as exc:
            return f"Failed to extract data: {exc}"
        except Exception as exc:
            return f"Failed to process extracted JSON: {exc}"

    def transform_load_context(self, file_path: str) -> str:
        """Return the top 3 rows of a CSV, JSON, or Parquet dataset as context for code generation."""
        resolved_path = self._resolve_input_path(file_path)
        if not os.path.exists(resolved_path):
            return f"File not found: {file_path}"

        file_extension = os.path.splitext(resolved_path)[1].lower()
        if file_extension == ".csv":
            df = pd.read_csv(resolved_path)
        elif file_extension == ".json":
            try:
                df = pd.read_json(resolved_path, lines=True)
            except ValueError:
                df = pd.read_json(resolved_path)
        elif file_extension == ".parquet":
            df = pd.read_parquet(resolved_path)
        else:
            return f"Unsupported file format: {file_extension}"

        return str(df.head(3))

    def execute_code(self, code: str) -> str:
        """Execute generated Pandas transformation code inside a namespace with pd and os."""
        try:
            exec_namespace = {"pd": pd, "os": os}
            exec(code, exec_namespace, exec_namespace)
            return "Code executed successfully."
        except Exception as exc:
            return f"Failed to execute code: {exc}"
