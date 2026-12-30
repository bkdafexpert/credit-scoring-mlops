"""Configuration de l'API, lue dans les variables d'environnement ou le fichier `.env`."""

from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "production"
    api_key: SecretStr | None = None
    model_dir: Path = Path("models")
    database_url: SecretStr | None = None  # absente : appels journalisés sur la sortie standard uniquement
    db_timeout_s: float = 2.0

    @model_validator(mode="after")
    def _api_key_required(self):
        has_key = self.api_key is not None and self.api_key.get_secret_value()
        if self.app_env not in {"dev", "test"} and not has_key:
            raise ValueError("API_KEY est obligatoire hors développement (APP_ENV=dev pour s'en passer en local)")
        return self
