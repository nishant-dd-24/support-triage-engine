"""Runtime settings, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    mode: Literal["mock", "live"] = "mock"

    llm_api_url: HttpUrl | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    # Provider-specific request fields, as a JSON object. They cannot replace the ones we set.
    llm_extra_body: dict[str, Any] = Field(default_factory=dict)

    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    minutes_saved_per_draft: float = Field(default=4.5, ge=0.0)

    database_path: Path = Path("triage.db")
    sop_path: Path = PROJECT_ROOT / "knowledge_base" / "sops.json"

    @model_validator(mode="after")
    def require_endpoint_in_live_mode(self) -> Self:
        if self.mode == "live" and self.llm_api_url is None:
            raise ValueError("MODE=live requires LLM_API_URL")
        return self
