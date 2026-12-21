"""Root command line interface: `uv run medbench <group> <command>`."""

import argparse
import sys
from pathlib import Path

import typer
import yaml

from medbench import __version__
from medbench.baselines.commands import baselines_app
from medbench.data import TASKS, download, load_config, verified
from medbench.data.commands import data_app
from medbench.eval.commands import eval_app
from medbench.llm.commands import llm_app
from medbench.llm.config import embedding_settings, env_values, load
from medbench.llm.runner import run
from medbench.report import report

app = typer.Typer(help="MedBench NLP 2026 — RuMedBench tooling.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(eval_app, name="eval")
app.add_typer(baselines_app, name="baselines")
app.add_typer(llm_app, name="llm")


EXPERIMENTS = (
    "llm_openai",
    "llm_openai_kb02-clinical-v1",
    "llm_openai_kb02-hybrid",
)


def options(p, all_runs=False):
    if not all_runs:
        p.add_argument("--config", default="configs/llm_openai.yaml")
    p.add_argument("--data-config", default="configs/data.yaml")
    p.add_argument("--model", action="append")
    p.add_argument("--task", choices=TASKS, action="append")
    p.add_argument("--role", choices=("tune", "final", "submit"), default="tune")
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--justification")
    p.add_argument("--results-dir", default="results")
    if all_runs:
        p.add_argument("--include-full-ontology", action="store_true")


def parser():
    p = argparse.ArgumentParser(
        prog="medbench", description="Standalone MedBench: data, llm, evaluation"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="group", required=True)
    d = sub.add_parser("data").add_subparsers(dest="command", required=True)
    for command in ("download", "verify"):
        a = d.add_parser(command)
        a.add_argument("--config", default="configs/data.yaml")
        a.add_argument("--task", choices=TASKS)
        if command == "download":
            a.add_argument("--force", action="store_true")
    l = sub.add_parser("llm").add_subparsers(dest="command", required=True)
    a = l.add_parser("models")
    a.add_argument("--config", default="configs/llm_openai.yaml")
    a.add_argument("--embeddings", action="store_true")
    options(l.add_parser("run"))
    options(l.add_parser("run-all"), True)
    e = sub.add_parser("eval").add_subparsers(dest="command", required=True)
    a = e.add_parser("leaderboard")
    a.add_argument("--results-dir", default="results")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        if a.group == "data":
            dc = load_config(a.config)
            if a.command == "download":
                download(dc, a.force, a.task)
            else:
                for s in dc["files"]:
                    if a.task and a.task != s["task"]:
                        continue
                    verified(dc, s)
                    print(f"OK: {s['task']}/{s['split']} ({s['rows']})")
            return 0
        if a.group == "eval":
            report(a.results_dir)
            return 0
        if a.command == "models":
            cfg = load(a.config)
            env = env_values()
            client = cfg.chat_client
            if a.embeddings:
                raw = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
                r = raw.get("retrieval") or {}
                settings, client = embedding_settings(
                    r, env, cfg.base_url, client.key, cfg.timeout_s
                )
                if settings["embedding_provider"] == "custom":
                    model = (
                        env.get("EMBEDDING_MODEL")
                        or r.get("embedding_model")
                        or "(endpoint-defined)"
                    )
                    vector = client.embeddings(model, ["Проверка эмбеддера"])[0]
                    print(
                        f"Custom embedding: OK; model={model}; dimension={len(vector)}; endpoint={client.base_url}"
                    )
                    return 0
            print("\n".join(client.models()))
            return 0
        tasks = a.task or ["RuMedNLI"]
        models = a.model or [None]
        dc = load_config(a.data_config)
        if a.command == "run-all":
            if a.role == "final":
                raise ValueError(
                    "Choose a frozen configuration explicitly using llm run --role final; run-all is for tune or submit"
                )
            configs = [
                f"configs/{x}.yaml"
                for x in EXPERIMENTS
                if a.include_full_ontology or "kb04" not in x
            ]
        else:
            configs = [a.config]
        for model in models:
            for path in configs:
                cfg = load(path, model, a.concurrency)
                for task in tasks:
                    if (
                        a.command == "run-all"
                        and task == "RuMedTest"
                        and cfg.retrieval
                        and cfg.retrieval.mode in ("train", "hybrid")
                    ):
                        print(f"Skip {path}: RuMedTest has no train split")
                        continue
                    print(f"Experiment {path} / {task} / {a.role}", flush=True)
                    run(cfg, task, a.role, dc, a.results_dir, a.limit, a.justification)
                    if not a.limit:
                        report(a.results_dir)
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    app()
