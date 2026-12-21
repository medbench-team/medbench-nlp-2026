"""Minimal OpenAI-compatible transport; no new SDK dependency."""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import urlsplit


class RemoteError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(message)


def validate_url(value: str) -> str:
    value = value.strip().rstrip("/")
    p = urlsplit(value)
    if (
        p.scheme not in ("http", "https")
        or not p.hostname
        or p.username
        or p.password
        or p.query
        or p.fragment
    ):
        raise ValueError(
            "Endpoint must be an HTTP(S) URL without credentials, query or fragment"
        )
    return value


def normalize_url(value: str) -> str:
    value = validate_url(value)
    return value if value.endswith("/v1") else value + "/v1"


def validate_vectors(vectors, expected_count):
    if len(vectors) != expected_count:
        raise ValueError("Embedding count mismatch")
    dimension = None
    for vector in vectors:
        if (
            not isinstance(vector, list)
            or not vector
            or not all(type(x) in (int, float) and math.isfinite(x) for x in vector)
        ):
            raise ValueError(
                "Expected embedding to be a non-empty array of finite numbers; scalar response is not supported"
            )
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise ValueError("Inconsistent embedding dimensions")
        if not any(vector):
            raise ValueError("Zero embedding vector")
    return vectors


class RemoteClient:
    provider = "openai"

    def __init__(self, base_url: str, key: str, timeout: float = 120):
        self.base_url = normalize_url(base_url)
        self.key = key
        self.timeout = timeout

    def request(self, endpoint: str, payload=None):
        req = urllib.request.Request(
            self.base_url + endpoint,
            data=None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode(),
            headers={
                **({"Authorization": "Bearer " + self.key} if self.key else {}),
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise RemoteError(
                e.code,
                f"{self.provider} API {endpoint or self.base_url}: HTTP {e.code}",
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RemoteError(
                503,
                f"{self.provider} API {endpoint or self.base_url}: {type(e).__name__}",
            ) from None
        except (ValueError, UnicodeError):
            raise RemoteError(
                502, f"{self.provider} API {endpoint or self.base_url}: invalid JSON"
            ) from None

    def models(self):
        return sorted(x["id"] for x in self.request("/models")["data"])

    def embeddings(self, model, texts, retries=4):
        for attempt in range(retries + 1):
            try:
                result = self.request("/embeddings", {"model": model, "input": texts})
                rows = sorted(result["data"], key=lambda x: x["index"])
                if [r["index"] for r in rows] != list(range(len(texts))):
                    raise ValueError("Invalid embedding response indices")
                return validate_vectors([x["embedding"] for x in rows], len(texts))
            except RemoteError as exc:
                if (
                    exc.status_code not in (408, 409, 425, 429, 500, 502, 503, 504)
                    or attempt == retries
                ):
                    raise
                time.sleep(min(2**attempt, 16))


class CustomEmbeddingClient(RemoteClient):
    """A single-text HTTP endpoint. The URL is the complete POST path."""

    provider = "custom"

    def __init__(
        self, endpoint: str, key: str = "", timeout: float = 120, concurrency: int = 8
    ):
        self.base_url = validate_url(endpoint)
        self.key = key
        self.timeout = timeout
        if concurrency < 1:
            raise ValueError("EMBEDDING_CONCURRENCY must be positive")
        self.concurrency = concurrency

    def models(self):
        raise ValueError(
            "Custom embedding API has no model catalog; use llm models --embeddings to probe the endpoint"
        )

    def _embed_one(self, text, retries):
        for attempt in range(retries + 1):
            try:
                result = self.request("", {"text": text})
                if not isinstance(result, dict) or "embedding" not in result:
                    raise ValueError(
                        "Custom embedding response must contain an embedding field"
                    )
                return validate_vectors([result["embedding"]], 1)[0]
            except RemoteError as exc:
                if (
                    exc.status_code not in (408, 409, 425, 429, 500, 502, 503, 504)
                    or attempt == retries
                ):
                    raise
                time.sleep(min(2**attempt, 16))

    def embeddings(self, model, texts, retries=4):
        # Model is a cache/experiment identifier; the endpoint selects the actual model.
        if not texts:
            return []
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(texts))) as pool:
            vectors = list(pool.map(lambda text: self._embed_one(text, retries), texts))
        return validate_vectors(vectors, len(texts))


class RemoteChat:
    def __init__(self, client, model, generation, extra_body=None):
        self.client, self.model, self.gen = client, model, generation
        self.extra_body = dict(extra_body or {})
        if set(self.extra_body) & {
            "model",
            "messages",
            "temperature",
            "max_tokens",
            "stream",
        }:
            raise ValueError("chat_extra_body must not override core request fields")

    async def ainvoke(self, messages):
        payload = dict(
            self.extra_body,
            model=self.model,
            messages=messages,
            temperature=self.gen.temperature,
            max_tokens=self.gen.num_predict,
            stream=False,
        )
        data = await asyncio.to_thread(
            self.client.request, "/chat/completions", payload
        )
        try:
            message = data["choices"][0]["message"]
            usage = data.get("usage") or {}
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise ValueError("non-text content")
            return SimpleNamespace(
                content=content,
                usage_metadata={
                    "input_tokens": usage.get("prompt_tokens") or 0,
                    "output_tokens": usage.get("completion_tokens") or 0,
                },
                additional_kwargs={
                    "reasoning_content": message.get("reasoning_content") or ""
                },
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise RemoteError(
                502, "OpenAI-compatible chat: malformed response"
            ) from None
