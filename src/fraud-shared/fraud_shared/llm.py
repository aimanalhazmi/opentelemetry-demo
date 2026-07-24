"""Environment-driven LLM provider selection shared by the OpenAI-compatible
detectors. Provider, model, endpoint, and API key are read from the environment
so they can be changed without editing code:

    FRAUD_LLM_PROVIDER     openai | gemini | academiccloud | deepinfra | custom
    FRAUD_LLM_MODEL        model name for the endpoint (a provider default applies if unset)
    FRAUD_LLM_TEMPERATURE  sampling temperature (default 0.0)
    FRAUD_LLM_BASE_URL     endpoint override; required for provider=custom
    OPENAI_API_KEY / GEMINI_API_KEY / DEEPINFRA_API_KEY / FRAUD_LLM_API_KEY
"""
from dataclasses import dataclass
import os

from openai import OpenAI

# provider (base url or None for the SDK default, key variable, default model)
PROVIDERS = {
    "openai":        (None, "OPENAI_API_KEY", None),
    "deepinfra":     ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY", "openai/gpt-oss-120b"),
    "academiccloud": ("https://chat-ai.academiccloud.de/v1", "FRAUD_LLM_API_KEY", None),
    "gemini":        ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "custom":        (None, "FRAUD_LLM_API_KEY", None),
}


@dataclass
class LlmConfig:
    provider: str
    apiKey: str
    baseUrl: str | None
    model: str
    temperature: float

    def client(self, **kwargs) -> OpenAI:
        return OpenAI(api_key=self.apiKey, base_url=self.baseUrl, **kwargs)


def llmConfig(provider: str | None = None, apiKey: str | None = None,
              defaultProvider: str = "deepinfra") -> LlmConfig:
    """Resolve the active provider from the environment. `provider` and `apiKey`
    override the environment when a caller selects a backend explicitly."""
    provider = (provider or os.environ.get("FRAUD_LLM_PROVIDER", defaultProvider)).strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown FRAUD_LLM_PROVIDER: {provider!r} (expected one of {', '.join(PROVIDERS)})")
    defaultUrl, keyVar, defaultModel = PROVIDERS[provider]

    baseUrl = os.environ.get("FRAUD_LLM_BASE_URL") or defaultUrl
    if provider == "custom" and not baseUrl:
        raise ValueError("FRAUD_LLM_PROVIDER=custom requires FRAUD_LLM_BASE_URL")

    apiKey = apiKey or os.environ.get(keyVar) or os.environ.get("FRAUD_LLM_API_KEY")
    if not apiKey:
        wanted = keyVar if keyVar == "FRAUD_LLM_API_KEY" else f"{keyVar} or FRAUD_LLM_API_KEY"
        raise ValueError(f"Missing API key: set {wanted} for FRAUD_LLM_PROVIDER={provider}")

    model = os.environ.get("FRAUD_LLM_MODEL") or defaultModel
    if not model:
        raise ValueError(f"Missing model: set FRAUD_LLM_MODEL for FRAUD_LLM_PROVIDER={provider}")

    return LlmConfig(provider, apiKey, baseUrl, model, float(os.environ.get("FRAUD_LLM_TEMPERATURE", "0.0")))
