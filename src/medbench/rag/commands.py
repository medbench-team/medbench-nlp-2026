"""Typer commands for remote retrieval experiments."""

from pathlib import Path

import typer
import yaml

from medbench.data import DataError, load_config
from medbench.eval import EvalError
from medbench.eval.predictions import LABELS
from medbench.rag.config import embedding_settings, env_values, load
from medbench.rag.report import report
from medbench.rag.runner import run

rag_app = typer.Typer(
    help="Remote zero-shot, knowledge and hybrid RAG.", no_args_is_help=True
)
CONFIGS = Path("configs/rag")
ZERO = CONFIGS / "zero_shot.yaml"
ERRORS = (
    DataError,
    EvalError,
    ValueError,
    OSError,
    RuntimeError,
    KeyError,
    yaml.YAMLError,
)


@rag_app.command("models")
def models(config: Path = ZERO, embeddings: bool = False):
    """List server aliases or probe a custom embedding service."""
    try:
        cfg = load(config)
        client = cfg.chat_client
        if embeddings:
            raw = yaml.safe_load(config.read_text(encoding="utf-8"))
            env = env_values()
            settings, client = embedding_settings(
                raw.get("retrieval"), env, cfg.base_url, client.key, cfg.timeout_s
            )
            if settings["embedding_provider"] == "custom":
                alias = env.get("EMBEDDING_MODEL") or "default"
                vector = client.embeddings(alias, ["Проверка"])[0]
                typer.echo(f"Embedding dimension: {len(vector)}")
                return
        typer.echo("\n".join(client.models()))
    except ERRORS as exc:
        raise typer.BadParameter(str(exc)) from exc


@rag_app.command("run")
def experiment(
    config: Path = ZERO,
    model: list[str] | None = typer.Option(None, "--model"),
    task: list[str] | None = typer.Option(None, "--task"),
    role: str = "tune",
    limit: int | None = typer.Option(None, min=1),
    concurrency: int | None = typer.Option(None, min=1),
    data_config: Path = Path("configs/data.yaml"),
    results_dir: Path = Path("results"),
    justification: str | None = None,
    all_modes: bool = False,
):
    """Run one config or compare all three modes on tune."""
    tasks = task or ["RuMedNLI"]
    if any(t not in LABELS for t in tasks):
        raise typer.BadParameter("Expected RuMedNLI, RuMedDaNet or RuMedTest")
    if all_modes and (role != "tune" or config != ZERO):
        raise typer.BadParameter("--all-modes requires tune and no custom config")
    paths = (
        [ZERO, CONFIGS / "knowledge.yaml", CONFIGS / "hybrid.yaml"]
        if all_modes
        else [config]
    )
    try:
        dc = load_config(data_config)
        for alias in model or [None]:
            configs = [load(path, alias, concurrency) for path in paths]
            for cfg in configs:
                for name in tasks:
                    run(cfg, name, role, dc, results_dir, limit, justification)
        if not limit:
            report(results_dir)
    except ERRORS as exc:
        raise typer.BadParameter(str(exc)) from exc


@rag_app.command("report")
def summary(results_dir: Path = Path("results")):
    """Rebuild the separate RAG report from completed runs."""
    try:
        report(results_dir)
    except ERRORS as exc:
        raise typer.BadParameter(str(exc)) from exc
