"""Tests for Redis fallback cache, ETL tools, and path-safe data file exploration."""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from data_agent.tools.cache import CacheBackend
from data_agent.tools.etl import ETLTools
from data_agent.web.files_service import list_data_files, preview_data_file, resolve_safe_data_path


def test_cache_memory_fallback_and_ttl():
    cache = CacheBackend(redis_url="redis://127.0.0.1:1/0")
    status = cache.status()
    assert status["backend"] == "memory"
    assert status["fallback"] is True

    cache.set("data_agent:test:1", {"tables": [1, 2]}, ttl_seconds=60)
    assert cache.get("data_agent:test:1") == {"tables": [1, 2]}

    removed = cache.clear_prefix("data_agent:test:")
    assert removed == 1
    assert cache.get("data_agent:test:1") is None


def test_resolve_safe_data_path_blocks_traversal():
    with pytest.raises(ValueError):
        resolve_safe_data_path("../pyproject.toml")
    with pytest.raises(ValueError):
        resolve_safe_data_path("../../Windows/System32")


def test_list_and_preview_existing_data_files():
    files = list_data_files()
    paths = {f["path"] for f in files}
    assert "extract/extracted_data.csv" in paths

    preview = preview_data_file("extract/extracted_data.csv", limit=5)
    assert preview["columns"] == ["name", "url"]
    assert len(preview["rows"]) == 5


def test_etl_tools_extract_load_handles_results_and_list():
    tools = ETLTools()
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"results": [{"name": "bulbasaur", "id": 1}]}
        mock_resp.raise_for_status.return_value = None

        with patch("data_agent.tools.etl.requests.get", return_value=mock_resp):
            msg = tools.extract_load("https://example.com/api", tmpdir, "csv")

        assert "successfully extracted" in msg
        out_csv = os.path.join(tmpdir, "extracted_data.csv")
        assert os.path.isfile(out_csv)
        ctx = tools.transform_load_context(out_csv)
        assert "bulbasaur" in ctx
