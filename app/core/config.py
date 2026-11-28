from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.enums import Environment


class Settings(BaseSettings):
    # Application settings
    app_name: str = "Indexora"
    environment: Environment = Environment.DEVELOPMENT

    # Logging configuration
    log_level: str = "INFO"

    # Database configuration
    database_url: str = "sqlite+aiosqlite:///./data/indexora.db"

    # AI configuration
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # File storage configuration
    upload_dir: Path = Path("./data/uploads")
    max_upload_size: int = 10 * 1024 * 1024  # 10 MB

    # Environment variable configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
