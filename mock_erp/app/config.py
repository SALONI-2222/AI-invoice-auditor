"""mock-erp settings from environment variables. Credentials arrive at run time via compose env_file."""
from functools import lru_cache

from psycopg.conninfo import make_conninfo
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    postgres_host: str = "postgres"  # compose service name, never localhost
    postgres_port: int = 5432        # container port
    postgres_db: str = "invoice_auditor"
    postgres_user: str
    postgres_password: str
    startup_dependency_timeout: int = 60
    log_level: str = "INFO"

    @property
    def conninfo(self) -> str:
        return make_conninfo(host=self.postgres_host, port=self.postgres_port, dbname=self.postgres_db,
                             user=self.postgres_user, password=self.postgres_password)


@lru_cache
def get_settings() -> Settings:
    return Settings()
