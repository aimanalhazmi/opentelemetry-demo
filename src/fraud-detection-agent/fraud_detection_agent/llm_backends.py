"""
llm_backends.py — LLM provider abstraction for the ReAct fraud-detection
loop. agent.py's analyze_order() drives every provider through the same
four-member surface (name / build_messages / call / append_tool_results) so
its round-by-round loop, tool dispatch, and verdict parsing stay
provider-agnostic. Provider-specific wire formats (Gemini's Content/Part
objects vs. plain OpenAI-style dict messages) never leak past this module.

Select via LLM_PROVIDER=gemini (default) or LLM_PROVIDER=deepinfra.
DeepInfra exposes an OpenAI-compatible endpoint
(https://api.deepinfra.com/v1/openai), so its backend uses the `openai`
SDK pointed at that base_url rather than a bespoke HTTP client -- this is
DeepInfra's own documented integration path. DEEPINFRA_MODEL selects which
model to use against that endpoint (default: openai/gpt-oss-120b).
"""

import json
import os
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import openai

from fraud_detection_agent.tools import OPENAI_TOOL_SCHEMAS, TOOL_DECLARATIONS

GEMINI_MODEL = "gemini-2.5-flash"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
DEFAULT_DEEPINFRA_MODEL = "openai/gpt-oss-120b"


class Turn:
    """One normalized LLM round: either tool_calls to execute, or a final
    text response (never both, matching the ReAct loop's break condition).
    usage is (input_tokens, output_tokens) read directly off the real API
    response -- never estimated."""

    __slots__ = ("tool_calls", "text", "usage")

    def __init__(self, tool_calls: list, text: str | None, usage: dict):
        self.tool_calls = tool_calls
        self.text = text
        self.usage = usage


class GeminiBackend:
    name = "gemini"
    model = GEMINI_MODEL

    def __init__(self, api_key: str | None = None):
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        self._client = genai.Client(api_key=api_key)
        self._config = None  # built once build_messages() knows the system prompt

    def build_messages(self, system_prompt: str, order_dict: dict) -> list:
        self._config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[TOOL_DECLARATIONS],
            temperature=0.0,
        )
        return [
            genai_types.Content(
                role="user",
                parts=[genai_types.Part(
                    text=f"Analyze this transaction for fraud:\n\n{json.dumps(order_dict, indent=2)}"
                )],
            )
        ]

    def _call_with_retry(self, messages: list):
        """Exponential backoff on 503 (transient overload) only -- a 429
        (quota exhausted) is not retryable within a request and should
        surface immediately rather than spin through 4 doomed attempts."""
        max_retries = 4
        for attempt in range(max_retries):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=messages, config=self._config,
                )
            except genai_errors.ServerError:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"[gemini] 503 -- retrying in {wait}s (attempt {attempt + 1})", flush=True)
                time.sleep(wait)

    def call(self, messages: list) -> "Turn | None":
        response = self._call_with_retry(messages)

        if not response.candidates:
            print("[gemini] WARNING: no usable content (finish_reason=NO_CANDIDATES)", flush=True)
            return None
        content = response.candidates[0].content
        if content is None or not content.parts:
            print(
                f"[gemini] WARNING: no usable content "
                f"(finish_reason={response.candidates[0].finish_reason})",
                flush=True,
            )
            return None

        messages.append(content)  # extend conversation history in place

        function_calls = [p.function_call for p in content.parts if p.function_call]
        tool_calls = [{"id": None, "name": fc.name, "args": dict(fc.args)} for fc in function_calls]
        text = None if tool_calls else "".join(p.text for p in content.parts if p.text)

        usage = response.usage_metadata
        return Turn(
            tool_calls=tool_calls,
            text=text,
            usage={
                "input_tokens": usage.prompt_token_count if usage else 0,
                "output_tokens": usage.candidates_token_count if usage else 0,
            },
        )

    def append_tool_results(self, messages: list, tool_calls: list, results: list) -> None:
        parts = [
            genai_types.Part(function_response=genai_types.FunctionResponse(name=tc["name"], response=res))
            for tc, res in zip(tool_calls, results)
        ]
        messages.append(genai_types.Content(role="user", parts=parts))


class DeepInfraBackend:
    """OpenAI-compatible chat completions against DeepInfra."""

    name = "deepinfra"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        api_key = api_key or os.environ.get("DEEPINFRA_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPINFRA_API_KEY environment variable is not set")
        self.model = model or os.environ.get("DEEPINFRA_MODEL", DEFAULT_DEEPINFRA_MODEL)
        # Explicit timeout, not the SDK default (600s) -- at 5,000+ order scale
        # a single hung request stalling a worker thread for up to 10 minutes
        # is a real tail-latency risk. 60s is well above the ~15-35s per-round
        # latencies observed in testing (including under concurrency), so this
        # only bounds genuine hangs, it doesn't touch normal request timing.
        self._client = openai.OpenAI(api_key=api_key, base_url=DEEPINFRA_BASE_URL, timeout=60.0)

    def build_messages(self, system_prompt: str, order_dict: dict) -> list:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this transaction for fraud:\n\n{json.dumps(order_dict, indent=2)}"},
        ]

    def call(self, messages: list) -> "Turn | None":
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=OPENAI_TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.0,
        )
        if not response.choices:
            print("[deepinfra] WARNING: no usable content (no choices in response)", flush=True)
            return None
        choice = response.choices[0]
        if choice.message is None:
            print(f"[deepinfra] WARNING: no usable content (finish_reason={choice.finish_reason})", flush=True)
            return None
        message = choice.message

        # Preserve the raw assistant turn (incl. tool_calls) in history --
        # the OpenAI wire format requires it verbatim so a later "tool" role
        # message can be matched back to the call it answers via tool_call_id.
        messages.append(message.model_dump())

        tool_calls = []
        for tc in (message.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError as e:
                print(
                    f"[deepinfra] MALFORMED tool call args: tool={tc.function.name} "
                    f"raw_args={tc.function.arguments!r} error={e}",
                    flush=True,
                )
                # Not a dict the tool functions' **kwargs will accept -- dispatch()
                # turns this into a structured tool error rather than crashing.
                args = {"_malformed_arguments": tc.function.arguments, "_parse_error": str(e)}
            tool_calls.append({"id": tc.id, "name": tc.function.name, "args": args})

        text = None if tool_calls else message.content
        usage = response.usage
        return Turn(
            tool_calls=tool_calls,
            text=text,
            usage={
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
            },
        )

    def append_tool_results(self, messages: list, tool_calls: list, results: list) -> None:
        for tc, result in zip(tool_calls, results):
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result),
            })


def make_backend(provider: str | None = None, api_key: str | None = None, default: str = "gemini"):
    """Build the configured LLM backend. LLM_PROVIDER env var selects it
    ("gemini" or "deepinfra"); pass provider= to override explicitly (e.g.
    for a side-by-side comparison script). `default` is what's used when
    neither provider= nor LLM_PROVIDER is set -- callers for whom Gemini's
    daily quota makes it unusable (e.g. batch evaluation) should pass
    default="deepinfra" rather than relying on this function's own
    fallback, so a missing LLM_PROVIDER doesn't silently pick a provider
    that can't sustain the actual workload."""
    provider = (provider or os.environ.get("LLM_PROVIDER", default)).strip().lower()
    if provider == "gemini":
        return GeminiBackend(api_key=api_key)
    if provider == "deepinfra":
        return DeepInfraBackend(api_key=api_key)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (expected 'gemini' or 'deepinfra')")
