"""UI settings from environment variables (compose env_file + environment)."""
from functools import lru_cache

from psycopg.conninfo import make_conninfo
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "invoice_auditor"
    postgres_user: str
    postgres_password: str
    agent_url: str = "http://agent:8000"   # service name + container port, never localhost
    agent_timeout_seconds: float = 180.0    # questions may retry up to 4 generations
    reports_dir: str = "/app/data/reports"  # same path as in the agent, mounted read-only

    @property
    def conninfo(self) -> str:
        return make_conninfo(host=self.postgres_host, port=self.postgres_port, dbname=self.postgres_db,
                             user=self.postgres_user, password=self.postgres_password)


@lru_cache
def get_settings() -> Settings:
    return Settings()
