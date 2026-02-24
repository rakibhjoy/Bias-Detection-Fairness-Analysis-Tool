"""
Configuration module for Bias Detection & Fairness Analysis Tool.
Loads environment variables and provides centralized settings.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- Application ---
    app_name: str = Field(default="BiasDetectionTool", alias="APP_NAME")
    app_version: str = Field(default="1.0.0", alias="APP_VERSION")
    debug: bool = Field(default=True, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # --- Server ---
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    dashboard_port: int = Field(default=8501, alias="DASHBOARD_PORT")

    # --- Database ---
    database_url: str = Field(
        default=f"sqlite+aiosqlite:///{BASE_DIR / 'bias_detection.db'}",
        alias="DATABASE_URL",
    )

    # --- Authentication ---
    secret_key: str = Field(
        default="dev-secret-key-change-in-production", alias="SECRET_KEY"
    )
    algorithm: str = Field(default="HS256", alias="ALGORITHM")
    access_token_expire_minutes: int = Field(
        default=1440, alias="ACCESS_TOKEN_EXPIRE_MINUTES"
    )

    # --- HuggingFace Models ---
    hf_model_cache: str = Field(default=str(BASE_DIR / "models" / "cache"), alias="HF_MODEL_CACHE")
    transformer_model: str = Field(
        default="distilbert-base-uncased", alias="TRANSFORMER_MODEL"
    )
    zero_shot_model: str = Field(
        default="facebook/bart-large-mnli", alias="ZERO_SHOT_MODEL"
    )

    # --- Redis ---
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")

    # --- Output Directories ---
    report_output_dir: str = Field(
        default=str(BASE_DIR / "reports"), alias="REPORT_OUTPUT_DIR"
    )
    dataset_output_dir: str = Field(
        default=str(BASE_DIR / "datasets" / "exports"), alias="DATASET_OUTPUT_DIR"
    )

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"
        populate_by_name = True


# Singleton settings instance
settings = Settings()


# Bias categories
BIAS_CATEGORIES = [
    "gender",
    "age",
    "cultural",
    "religious",
    "socioeconomic",
]

# Severity levels
SEVERITY_LEVELS = {
    "low": (0.0, 0.3),
    "medium": (0.3, 0.6),
    "high": (0.6, 0.8),
    "critical": (0.8, 1.0),
}


def get_severity_label(score: float) -> str:
    """Map a bias score [0, 1] to a severity label."""
    for label, (lo, hi) in SEVERITY_LEVELS.items():
        if lo <= score < hi:
            return label
    return "critical"
