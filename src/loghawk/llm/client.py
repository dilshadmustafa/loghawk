"""Provider-neutral chat and embedding calls backed by the LiteLLM SDK."""

from collections.abc import Iterator, Sequence
import asyncio
from concurrent.futures import TimeoutError as FutureTimeout
from threading import Lock, Thread
import os
from typing import Any

import loghawk.config as config


_rca_loop = None
_rca_loop_lock = Lock()


def _rca_event_loop():
    """Keep LiteLLM's cached async HTTP clients on one persistent event loop."""
    global _rca_loop
    with _rca_loop_lock:
        if _rca_loop is None or _rca_loop.is_closed():
            loop = asyncio.new_event_loop()
            def serve():
                asyncio.set_event_loop(loop)
                loop.run_forever()
            Thread(target=serve, name="loghawk-rca-model-io", daemon=True).start()
            _rca_loop = loop
        return _rca_loop


def _cancellable_completion(kwargs, cancel_check):
    """Cancel the async provider wait when this RCA's persisted stop flag is set."""
    from litellm import acompletion
    cancel_check()
    future = asyncio.run_coroutine_threadsafe(acompletion(**kwargs), _rca_event_loop())
    try:
        while True:
            cancel_check()
            try:
                response = future.result(timeout=0.5)
            except FutureTimeout:
                if future.done():
                    # A provider TimeoutError is not a polling timeout.
                    return future.result()
                continue
            cancel_check()  # Discard a response racing with Stop.
            return response
    finally:
        if not future.done():
            future.cancel()


def _chat_model(model: str | None = None) -> str:
    name = (model or config.LH_LLM_MODEL).strip()
    if config.LH_LLM_PROVIDER == "ollama":
        if name.startswith(("ollama_chat/", "ollama/")):
            return name
        return "ollama_chat/" + name
    if "/" in name:
        return name
    prefixes = {
        "ollama": "ollama_chat/",
        "bedrock": "bedrock/",
        "azure_ai": "azure_ai/",
    }
    return prefixes[config.LH_LLM_PROVIDER] + name


def _embedding_model(model: str | None = None) -> str:
    name = (model or config.LH_EMBEDDING_MODEL).strip()
    if "/" in name:
        return name
    prefixes = {
        "ollama": "ollama/",
        "bedrock": "bedrock/",
        "azure_ai": "azure_ai/",
    }
    return prefixes[config.LH_LLM_PROVIDER] + name


class EmptyToolResponseError(RuntimeError):
    """A successful provider response contained neither visible text nor tool calls."""


class LiteLLMClient:
    """Small LogHawk interface over LiteLLM's normalized SDK responses."""

    def _chat_kwargs(self, model: str | None = None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": _chat_model(model),
            "timeout": config.LH_LLM_TIMEOUT_SECONDS,
        }
        if config.LH_LLM_BASE_URL:
            kwargs["api_base"] = config.LH_LLM_BASE_URL
        if config.LH_LLM_API_KEY:
            kwargs["api_key"] = config.LH_LLM_API_KEY
        if config.LH_LLM_PROVIDER == "bedrock":
            region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
            if region:
                kwargs["aws_region_name"] = region
        return kwargs

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        response_schema: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str:
        content, _response = self.complete_with_response(
            messages,
            response_schema=response_schema,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return content

    def complete_with_response(
        self,
        messages: Sequence[dict[str, str]],
        *,
        response_schema: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> tuple[str, Any]:
        from litellm import completion

        kwargs = self._chat_kwargs(model)
        kwargs.update(messages=list(messages), temperature=temperature)
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "loghawk_structured_response",
                    "schema": response_schema,
                },
            }
        response = completion(**kwargs)
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        if not content:
            raise RuntimeError(
                f"LLM provider returned an empty response (model={kwargs['model']})."
            )
        return str(content), response

    def complete_tool_turn(
        self, messages: list[dict], tools: list[dict], *, timeout: float,
        require_tool: bool = False, audit_callback=None,
        response_schema: dict[str, Any] | None = None, model: str | None = None,
        context_length: int | None = None, max_tokens: int | None = None,
        cancel_check=None,
    ) -> dict:
        """Native tool responses may legitimately contain no assistant text."""
        from litellm import completion

        kwargs = self._chat_kwargs(model or config.LH_LLM_TOOL_MODEL)
        output_limit = config.LH_LLM_TOOL_MAX_TOKENS if max_tokens is None else max_tokens
        context_limit = config.LH_LLM_TOOL_CONTEXT_LENGTH if context_length is None else context_length
        kwargs.update(messages=messages, temperature=0.1, timeout=timeout,
                      num_retries=0, max_tokens=output_limit)
        if config.LH_LLM_PROVIDER == "ollama":
            kwargs["num_ctx"] = context_limit
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "loghawk_investigation_assessment",
                    "schema": response_schema,
                },
            }
        if tools:
            kwargs.update(
                tools=tools,
                tool_choice="required" if require_tool else "auto",
            )
        response = completion(**kwargs) if cancel_check is None else _cancellable_completion(kwargs, cancel_check)
        choices = getattr(response, "choices", None) or []
        choice = choices[0] if choices else None
        message = choice.message.model_dump(exclude_none=True) if choice is not None else {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        calls = message.get("tool_calls") or []
        finish_reason = getattr(choice, "finish_reason", None)
        if audit_callback is not None:
            usage = getattr(response, "usage", None)
            if hasattr(usage, "model_dump"):
                usage = usage.model_dump(exclude_none=True)
            audit_callback({
                "returned_model": getattr(response, "model", None),
                "usage": usage if isinstance(usage, dict) else None,
                "response_diagnostics": {
                    "finish_reason": finish_reason,
                    "visible_content_chars": len(content),
                    "tool_call_count": len(calls),
                    "choice_count": len(choices),
                },
            })
        if choice is None:
            raise RuntimeError("Tool provider returned no response choices.")
        if finish_reason == "length":
            raise RuntimeError("Model reached its output-token limit; increase the configured maximum output tokens.")
        if finish_reason in {"content_filter", "refusal"} or message.get("refusal"):
            raise RuntimeError("Tool provider declined the response.")
        result = {"role": "assistant", "content": content}
        if calls:
            result["tool_calls"] = calls
        if not content.strip() and not calls:
            if finish_reason not in {None, "stop"}:
                raise RuntimeError("Tool provider returned an incomplete response without text or tool calls.")
            raise EmptyToolResponseError("Tool model returned neither text nor tool calls.")
        return result

    def explain_collector_evidence(
        self, messages: list[dict], *, timeout: float, audit_callback=None,
        response_schema: dict[str, Any] | None = None, model: str | None = None,
        context_length: int | None = None, max_tokens: int | None = None,
        cancel_check=None,
    ) -> str:
        """Generate text or a structured assessment without tools or automatic retries."""
        message = self.complete_tool_turn(
            messages, [], timeout=timeout, audit_callback=audit_callback,
            response_schema=response_schema, model=model,
            context_length=context_length, max_tokens=max_tokens, cancel_check=cancel_check,
        )
        if message.get("tool_calls"):
            raise RuntimeError("Explanation model returned tool calls; none were executed.")
        return message["content"]

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.3,
    ) -> Iterator[str]:
        from litellm import completion

        kwargs = self._chat_kwargs(model)
        kwargs.update(messages=list(messages), temperature=temperature, stream=True)
        for chunk in completion(**kwargs):
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            content = getattr(choices[0].delta, "content", None)
            if content:
                yield str(content)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        from litellm import embedding

        kwargs: dict[str, Any] = {
            "model": _embedding_model(),
            "input": list(texts),
            "timeout": config.LH_LLM_TIMEOUT_SECONDS,
        }
        if config.LH_EMBEDDING_BASE_URL:
            kwargs["api_base"] = config.LH_EMBEDDING_BASE_URL
        if config.LH_EMBEDDING_API_KEY:
            kwargs["api_key"] = config.LH_EMBEDDING_API_KEY
        response = embedding(**kwargs)
        def item_index(item: Any) -> int:
            return item["index"] if isinstance(item, dict) else item.index

        def item_embedding(item: Any) -> list[float]:
            value = item["embedding"] if isinstance(item, dict) else item.embedding
            return list(value)

        items = sorted(response.data, key=item_index)
        vectors = [item_embedding(item) for item in items]
        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding provider returned a different number of vectors "
                f"than inputs ({len(vectors)} != {len(texts)})."
            )
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise RuntimeError("Embedding provider returned inconsistent vector dimensions.")
        return vectors


def get_llm_client() -> LiteLLMClient:
    return LiteLLMClient()
