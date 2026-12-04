"""Provider configuration for OpenAI-compatible agent model APIs."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from agents import (
    AsyncOpenAI,
    ModelSettings,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)
from dotenv import load_dotenv


TASK1_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProviderSpec:
    api_key_env: str
    base_url: str | None


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model_name: str
    api_key: str
    base_url: str
    temperature: float


@dataclass
class ModelRuntime:
    settings: LLMSettings
    model: OpenAIChatCompletionsModel
    model_settings: ModelSettings
    client: AsyncOpenAI

    async def close(self) -> None:
        await self.client.close()


class LLMConfigurationError(ValueError):
    """Raised when provider configuration is missing or unsupported."""


PROVIDERS = {
    "groq": ProviderSpec(
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    ),
    "openai": ProviderSpec(
        api_key_env="OPENAI_API_KEY",
        base_url="https://api.openai.com/v1",
    ),
    "openai-compatible": ProviderSpec(api_key_env="LLM_API_KEY", base_url=None),
}


def load_llm_settings(environ: Mapping[str, str] | None = None) -> LLMSettings:
    if environ is None:
        load_dotenv(TASK1_ROOT / ".env")
        environ = os.environ

    provider = environ.get("LLM_PROVIDER", "groq").strip().lower()
    spec = PROVIDERS.get(provider)
    if spec is None:
        supported = ", ".join(PROVIDERS)
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER {provider!r}; choose one of: {supported}."
        )

    provider_model_env = f"{provider.upper().replace('-', '_')}_MODEL"
    model_name = (
        environ.get("LLM_MODEL", "").strip()
        or environ.get(provider_model_env, "").strip()
    )
    if not model_name:
        raise LLMConfigurationError(
            f"Set LLM_MODEL or {provider_model_env} to a model available from the provider."
        )

    provider_temperature_env = f"{provider.upper().replace('-', '_')}_TEMPERATURE"
    temperature_value = (
        environ.get("LLM_TEMPERATURE", "").strip()
        or environ.get(provider_temperature_env, "").strip()
        or "0.2"
    )
    try:
        temperature = float(temperature_value)
    except ValueError as error:
        raise LLMConfigurationError("LLM temperature must be a number from 0 to 2.") from error
    if not 0 <= temperature <= 2:
        raise LLMConfigurationError("LLM temperature must be a number from 0 to 2.")

    base_url = environ.get("LLM_BASE_URL", "").strip() or spec.base_url
    if not base_url:
        raise LLMConfigurationError(
            "Set LLM_BASE_URL when LLM_PROVIDER is 'openai-compatible'."
        )

    api_key = environ.get(spec.api_key_env, "").strip() or environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigurationError(
            f"Set {spec.api_key_env} (or LLM_API_KEY) in task1/.env."
        )

    return LLMSettings(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )


def create_model_runtime(settings: LLMSettings) -> ModelRuntime:
    client = AsyncOpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=60.0,
        max_retries=0,
    )
    model = OpenAIChatCompletionsModel(
        model=settings.model_name,
        openai_client=client,
    )
    set_tracing_disabled(True)
    return ModelRuntime(
        settings=settings,
        model=model,
        model_settings=ModelSettings(temperature=settings.temperature),
        client=client,
    )