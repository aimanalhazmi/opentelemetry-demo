"""Tests for the shared LLM provider selection."""

import pytest

from fraud_shared.llm import llmConfig


def resolve(monkeypatch, **env):
    for key in ("FRAUD_LLM_PROVIDER", "FRAUD_LLM_MODEL", "FRAUD_LLM_BASE_URL",
                "FRAUD_LLM_TEMPERATURE", "FRAUD_LLM_API_KEY",
                "OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPINFRA_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return llmConfig()


def testProviderDefaults(monkeypatch):
    cfg = resolve(monkeypatch, FRAUD_LLM_PROVIDER="deepinfra", DEEPINFRA_API_KEY="k")
    assert cfg.model == "openai/gpt-oss-120b"
    assert cfg.baseUrl.endswith("/openai")
    assert cfg.temperature == 0.0


def testEnvOverridesModelAndTemperature(monkeypatch):
    cfg = resolve(monkeypatch, FRAUD_LLM_PROVIDER="academiccloud", FRAUD_LLM_API_KEY="k",
                  FRAUD_LLM_MODEL="devstral-2-123b-instruct-2512", FRAUD_LLM_TEMPERATURE="0.5")
    assert cfg.model == "devstral-2-123b-instruct-2512"
    assert cfg.temperature == 0.5


def testGenericKeyIsFallback(monkeypatch):
    cfg = resolve(monkeypatch, FRAUD_LLM_PROVIDER="gemini", FRAUD_LLM_API_KEY="k")
    assert cfg.apiKey == "k"
    assert cfg.model == "gemini-2.5-flash"


def testDemoLlmEnvIsIgnored(monkeypatch):
    """The OTel demo's .env sets LLM_BASE_URL/LLM_MODEL to its mock LLM for
    product-reviews. The FRAUD_ prefix exists so those never reach us."""
    monkeypatch.setenv("LLM_BASE_URL", "http://llm:8000/v1")
    monkeypatch.setenv("LLM_MODEL", "astronomy-llm")
    cfg = resolve(monkeypatch, FRAUD_LLM_PROVIDER="deepinfra", FRAUD_LLM_API_KEY="k")
    assert cfg.baseUrl == "https://api.deepinfra.com/v1/openai"
    assert cfg.model == "openai/gpt-oss-120b"


def testCustomRequiresBaseUrl(monkeypatch):
    with pytest.raises(ValueError):
        resolve(monkeypatch, FRAUD_LLM_PROVIDER="custom", FRAUD_LLM_API_KEY="k", FRAUD_LLM_MODEL="m")


def testMissingKeyRejected(monkeypatch):
    with pytest.raises(ValueError):
        resolve(monkeypatch, FRAUD_LLM_PROVIDER="openai", FRAUD_LLM_MODEL="gpt-4o-mini")


def testUnknownProviderRejected(monkeypatch):
    with pytest.raises(ValueError):
        resolve(monkeypatch, FRAUD_LLM_PROVIDER="bogus", FRAUD_LLM_API_KEY="k")
