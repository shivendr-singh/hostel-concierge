import asyncio
import unittest

from agents import OpenAIChatCompletionsModel

from hostel_concierge.providers import (
    LLMConfigurationError,
    create_model_runtime,
    load_llm_settings,
)


class ProviderSettingsTests(unittest.TestCase):
    def test_groq_uses_groq_key_and_openai_compatible_endpoint(self) -> None:
        settings = load_llm_settings(
            {
                "LLM_PROVIDER": "groq",
                "GROQ_MODEL": "openai/gpt-oss-20b",
                "GROQ_TEMPERATURE": "0.2",
                "GROQ_API_KEY": "test-key",
            }
        )

        self.assertEqual(settings.api_key, "test-key")
        self.assertEqual(settings.model_name, "openai/gpt-oss-20b")
        self.assertEqual(settings.temperature, 0.2)
        self.assertEqual(settings.base_url, "https://api.groq.com/openai/v1")

    def test_provider_can_be_changed_to_openai(self) -> None:
        settings = load_llm_settings(
            {
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "test-model",
                "OPENAI_API_KEY": "test-key",
            }
        )

        self.assertEqual(settings.provider, "openai")
        self.assertEqual(settings.base_url, "https://api.openai.com/v1")

    def test_custom_compatible_provider_requires_endpoint(self) -> None:
        with self.assertRaises(LLMConfigurationError):
            load_llm_settings(
                {
                    "LLM_PROVIDER": "openai-compatible",
                    "LLM_MODEL": "test-model",
                    "LLM_API_KEY": "test-key",
                }
            )

    def test_custom_compatible_provider_accepts_endpoint(self) -> None:
        settings = load_llm_settings(
            {
                "LLM_PROVIDER": "openai-compatible",
                "LLM_MODEL": "test-model",
                "LLM_API_KEY": "test-key",
                "LLM_BASE_URL": "http://localhost:11434/v1",
            }
        )

        self.assertEqual(settings.base_url, "http://localhost:11434/v1")

    def test_model_factory_builds_agents_sdk_chat_model(self) -> None:
        settings = load_llm_settings(
            {
                "LLM_PROVIDER": "groq",
                "LLM_MODEL": "test-model",
                "GROQ_API_KEY": "test-key",
            }
        )
        runtime = create_model_runtime(settings)

        self.assertEqual(runtime.settings.model_name, "test-model")
        self.assertIsInstance(runtime.model, OpenAIChatCompletionsModel)
        self.assertEqual(runtime.model_settings.temperature, 0.2)
        asyncio.run(runtime.close())

    def test_generic_model_and_temperature_override_provider_defaults(self) -> None:
        settings = load_llm_settings(
            {
                "LLM_PROVIDER": "groq",
                "LLM_MODEL": "override-model",
                "GROQ_MODEL": "provider-model",
                "LLM_TEMPERATURE": "0.7",
                "GROQ_TEMPERATURE": "0.2",
                "GROQ_API_KEY": "test-key",
            }
        )

        self.assertEqual(settings.model_name, "override-model")
        self.assertEqual(settings.temperature, 0.7)


if __name__ == "__main__":
    unittest.main()