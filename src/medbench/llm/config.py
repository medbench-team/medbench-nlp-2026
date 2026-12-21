"""LLM run configuration (configs/llm_ceiling.yaml) and the API key (never logged)."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from medbench.data import TaskName
from medbench.llm.litellm_remote import (
    CustomEmbeddingClient,
    RemoteClient,
    normalize_url,
    validate_url,
)

DEFAULT_CONFIG = Path("configs/llm_ceiling.yaml")
ENV_FILE = Path(".env")
KEY_NAME = "OLLAMA_API_KEY"


class MissingApiKeyError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            f"Нет ключа {KEY_NAME}: задайте его в окружении или в файле .env (значение не выводится)."
        )


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = 0.0
    reasoning: bool = True
    num_predict: int = Field(8192, gt=0)


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = "https://ollama.com"
    models: tuple[str, ...]
    prompt_version: str = "v1"
    generation: Generation = Generation()
    concurrency: int = Field(4, ge=1, le=16)
    format_retries: int = Field(2, ge=0, le=5)
    http_retries: int = Field(5, ge=0, le=10)
    timeout_s: float = Field(300, gt=0)
    fallback: dict[TaskName, str | int]
    cache_path: Path = Path("data/llm_cache/cache.sqlite")


def load_llm_config(path: Path | str = DEFAULT_CONFIG) -> LLMConfig:
    return LLMConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    )


def run_params(config: LLMConfig) -> dict[str, Any]:
    """Parameters that define a run configuration (→ config_hash, spec 002)."""
    return {
        "prompt_version": config.prompt_version,
        "generation": config.generation.model_dump(),
        "format_retries": config.format_retries,
        "fallback": {str(k): v for k, v in config.fallback.items()},
    }


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def api_key(env_file: Path = ENV_FILE) -> str:
    key = os.environ.get(KEY_NAME) or _read_env_file(env_file).get(KEY_NAME)
    if not key:
        raise MissingApiKeyError()
    return key


def env_values(path=".env"):
    values = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ")
            if not line or line.startswith("#"):
                continue
            k, sep, v = line.partition("=")
            if not sep:
                raise ValueError(f"Invalid .env line for {k}")
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            values[k.strip()] = v
    return {**values, **os.environ}


def embedding_settings(raw, env, chat_url, chat_key, timeout):
    """Shared factory for retrieval and CLI probes. Never forward chat credentials to a custom API."""
    r = dict(raw or {})
    provider = (
        (env.get("EMBEDDING_PROVIDER") or r.get("embedding_provider") or "openai")
        .strip()
        .lower()
    )
    if provider not in ("openai", "custom"):
        raise ValueError("EMBEDDING_PROVIDER must be openai or custom")
    endpoint = env.get("EMBEDDING_BASE_URL") or r.get("embedding_base_url")
    if provider == "custom" and not endpoint:
        raise ValueError("Set EMBEDDING_BASE_URL to the complete custom POST endpoint")
    url = (
        validate_url(endpoint)
        if provider == "custom"
        else normalize_url(endpoint or chat_url)
    )
    key = env.get(
        "EMBEDDING_API_KEY",
        chat_key if provider == "openai" and url == chat_url else "",
    )
    concurrency = int(
        env.get("EMBEDDING_CONCURRENCY") or r.get("embedding_concurrency") or 8
    )
    if concurrency < 1:
        raise ValueError("EMBEDDING_CONCURRENCY must be positive")
    client = (
        CustomEmbeddingClient(url, key, timeout, concurrency)
        if provider == "custom"
        else RemoteClient(url, key, timeout)
    )
    return {
        "embedding_provider": provider,
        "embedding_base_url": url,
        "embedding_concurrency": concurrency,
    }, client


def load(path, model=None, concurrency=None):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    env = env_values()
    if raw.get("provider", "openai") not in ("openai", "litellm"):
        raise ValueError("Use OpenAI-compatible provider")
    url = normalize_url(
        env.get("OPENAI_BASE_URL")
        or raw.get("base_url")
        or "http://192.168.3.84:1235/v1"
    )
    key = env.get("OPENAI_API_KEY", "")
    r = raw.get("retrieval")
    r = None if not r or r.get("mode") == "none" else dict(r)
    embedding_client = None
    if r:
        r = {
            "k": 3,
            "batch_size": 16,
            "min_score": None,
            "max_context_chars": 4500,
            "index_dir": "data/llm_cache/embeddings",
            "query_prefix": "",
            "document_prefix": "",
            "embedding_revision": "unspecified",
            **r,
        }
        if r["mode"] not in ("train", "knowledge", "hybrid"):
            raise ValueError("Unknown retrieval mode")
        r["embedding_model"] = env.get("EMBEDDING_MODEL") or r.get(
            "embedding_model", ""
        )
        if not r["embedding_model"] or r["embedding_model"].startswith("REPLACE_"):
            raise ValueError(
                "Set EMBEDDING_MODEL in .env or retrieval.embedding_model in YAML"
            )
        r["embedding_revision"] = (
            env.get("EMBEDDING_MODEL_REVISION") or r["embedding_revision"]
        )
        settings, embedding_client = embedding_settings(
            r, env, url, key, raw.get("timeout_s", 120)
        )
        r.update(settings)
        if r["k"] < 1 or r["batch_size"] < 1 or r["max_context_chars"] < 1:
            raise ValueError("Invalid retrieval limits")
    gen = {
        "temperature": 0.0,
        "num_predict": 128,
        "reasoning": False,
        **raw.get("generation", {}),
    }
    models = (
        [model]
        if model
        else [env["OPENAI_MODEL"]]
        if env.get("OPENAI_MODEL")
        else raw.get("models", [])
    )
    c = {
        "base_url": url,
        "models": models,
        "model_revision": env.get("OPENAI_MODEL_REVISION")
        or raw.get("model_revision", "unspecified"),
        "generation": SimpleNamespace(**gen),
        "retrieval": SimpleNamespace(**r) if r else None,
        "prompt_version": raw.get("prompt_version", "v1"),
        "concurrency": concurrency or raw.get("concurrency", 1),
        "format_retries": raw.get("format_retries", 2),
        "http_retries": raw.get("http_retries", 3),
        "timeout_s": raw.get("timeout_s", 120),
        "fallback": raw.get(
            "fallback", {"RuMedNLI": "neutral", "RuMedDaNet": "да", "RuMedTest": 1}
        ),
        "cache_path": raw.get("cache_path", "data/llm_cache/openai.sqlite"),
        "chat_extra_body": raw.get("chat_extra_body", {}),
    }
    if (
        c["concurrency"] < 1
        or c["format_retries"] < 0
        or c["http_retries"] < 0
        or gen["num_predict"] < 1
    ):
        raise ValueError("Invalid generation settings")
    cfg = SimpleNamespace(**c)
    cfg.chat_client = RemoteClient(url, key, cfg.timeout_s)
    cfg.embedding_client = embedding_client
    return cfg
