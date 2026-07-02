from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-6", alias="ANTHROPIC_MODEL")
    anthropic_fallback_model: str = Field(default="", alias="ANTHROPIC_FALLBACK_MODEL")
    marco_demo_mode: bool = Field(default=False, alias="MARCO_DEMO_MODE")
    app_origin: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="APP_ORIGIN",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
