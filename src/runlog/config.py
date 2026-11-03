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
    # URL hosts kept as they are (exact match): public pages cited as sources. Every other host,
    # such as an Azure resource endpoint, is redacted.
    public_hosts: frozenset[str] = frozenset(
        {
            "arxiv.org",
            "azure.microsoft.com",
            "cloud.vast.ai",
            "developer.nvidia.com",
            "docs.nvidia.com",
            "docs.vast.ai",
            "github.com",
            "gnani.ai",
            "hub.docker.com",
            "huggingface.co",
            "lambda.ai",
            "learn.microsoft.com",
            "nvcr.io",
            "openai.com",
            "platform.openai.com",
            "pypi.org",
            "raw.githubusercontent.com",
            "runpod.io",
            "vast.ai",
        }
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
