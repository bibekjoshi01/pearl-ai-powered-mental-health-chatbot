from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    open_api_key: str
    DATABASE_URL: str = "sqlite:///./db.sqlite3"

settings = Settings()
