"""Settings, validated at startup. Every variable uses the RUNLOG_ prefix."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RUNLOG_", extra="forbid", frozen=True)

    # The canary's source: the owner's Azure secrets, loaded in memory only and never printed.
    env_azure_path: Path = Path("../.env.azure")
    bootstrap_resamples: Annotated[int, Field(gt=0)] = 2000
    bootstrap_seed: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
