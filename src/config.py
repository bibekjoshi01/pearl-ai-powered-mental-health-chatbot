from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    database_url: str = "sqlite:///./db.sqlite3"

    model_config = SettingsConfigDict(
        env_file=".env" if Path(".env").exists() else ".env.example",
        env_parse_json=True,
    )


settings = Settings()
