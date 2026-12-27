"""Конфигурация приложения MK Family AI-гид (единая точка настроек)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Настройки из .env / переменных окружения."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    port: int = Field(default=8000)
    timezone: str = Field(default="Asia/Aqtobe")
    database_path: str = Field(default="db/mk_family.db")
    source_json_path: str = Field(default="MK_Family_menu_database.json")
    public_base_url: str = Field(default="http://localhost:8000")

    # LLM (OpenAI-compatible)
    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.2)
    llm_timeout_sec: float = Field(default=25.0)
    llm_max_tool_iterations: int = Field(default=5)
    llm_input_cost_per_1m_usd: float = Field(default=0.15)
    llm_output_cost_per_1m_usd: float = Field(default=0.60)

    # Twilio WhatsApp Sandbox (официальный API)
    twilio_account_sid: str = Field(default="")
    twilio_auth_token: str = Field(default="")
    twilio_whatsapp_number: str = Field(default="whatsapp:+14155238886")
    twilio_sandbox_join_code: str = Field(default="")
    twilio_validate_signature: bool = Field(default=False)

    # Meta WhatsApp Cloud API (официальный API)
    meta_verify_token: str = Field(default="mk-family-verify-token")
    meta_access_token: str = Field(default="")
    meta_phone_number_id: str = Field(default="")
    meta_graph_api_version: str = Field(default="v21.0")

    # Безопасность
    rate_limit_per_minute: int = Field(default=30)
    operator_dashboard_pin: str = Field(default="")

    @property
    def db_abs_path(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def json_abs_path(self) -> Path:
        p = Path(self.source_json_path)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def schema_abs_path(self) -> Path:
        return BASE_DIR / "db" / "schema.sql"

    @property
    def reports_dir(self) -> Path:
        return BASE_DIR / "reports"

    @property
    def active_llm_api_key(self) -> str:
        if self.openai_api_key.strip():
            return self.openai_api_key.strip()
        if self.gemini_api_key.strip():
            return self.gemini_api_key.strip()
        return ""

    @property
    def active_llm_base_url(self) -> str:
        if not self.openai_api_key.strip() and self.gemini_api_key.strip():
            if self.llm_base_url == "https://api.openai.com/v1":
                return "https://generativelanguage.googleapis.com/v1beta/openai/"
        return self.llm_base_url.rstrip("/")

    @property
    def active_llm_model(self) -> str:
        if not self.openai_api_key.strip() and self.gemini_api_key.strip():
            if self.llm_model == "gpt-4o-mini":
                return "gemini-3.5-flash-lite"
        return self.llm_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
