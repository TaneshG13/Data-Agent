"""Centralized configuration and canonical filesystem paths for Data Agent."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "docs"
GRAPHS_DIR = DOCS_DIR / "assets" / "graphs"
SCREENSHOTS_DIR = DOCS_DIR / "assets" / "screenshots"
STATIC_DIR = PACKAGE_DIR / "web" / "static"


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment variables."""

    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    low_model: str = os.getenv("DEEPSEEK_LOW_MODEL", "deepseek-flash")
    high_model: str = os.getenv("DEEPSEEK_HIGH_MODEL", "deepseek-v4-pro")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    db_host: str = os.environ.get("host", "localhost")
    db_port: int = int(os.environ.get("port", "5432"))
    db_name: str = os.environ.get("database", "postgres")
    db_user: str = os.environ.get("user", "postgres")
    db_password: str = os.environ.get("password", "")


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        low_model=os.getenv("DEEPSEEK_LOW_MODEL", "deepseek-flash"),
        high_model=os.getenv("DEEPSEEK_HIGH_MODEL", "deepseek-v4-pro"),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        db_host=os.environ.get("host", "localhost"),
        db_port=int(os.environ.get("port", "5432")),
        db_name=os.environ.get("database", "postgres"),
        db_user=os.environ.get("user", "postgres"),
        db_password=os.environ.get("password", ""),
    )


def get_db_config_from_env() -> dict[str, Any]:
    """Build a psycopg2-compatible connection dictionary from environment variables."""
    settings = get_settings()
    return {
        "host": settings.db_host,
        "port": settings.db_port,
        "user": settings.db_user,
        "password": settings.db_password,
        "dbname": settings.db_name,
    }
