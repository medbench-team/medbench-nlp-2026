"""Models × tasks × roles → LangGraph per example → save_run (spec 002)."""

import asyncio
import json
import sqlite3
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from medbench.data import LABELS, DataConfig, Role, TaskName, get_role, sha
from medbench.data.roles import ROLE_TABLE
from medbench.eval import FinalRunExistsError, Prediction, save_run
from medbench.eval.runs import RESULTS_DIR
from medbench.llm.cache import ResponseCache
from medbench.llm.config import LLMConfig, load_llm_config, run_params
from medbench.llm.graph import ExampleResult, build_graph, run_examples
from medbench.llm.litellm_remote import RemoteChat, RemoteError
from medbench.llm.prompts import build_messages, correction, parse
from medbench.llm.provider import call, list_cloud_models, make_chat
from medbench.llm.retrieval import digest, prepare_builder

APPROACH = "llm-zero-shot"
LLM_TASKS = (TaskName.NLI, TaskName.DANET, TaskName.TEST)
CHUNK = 50


@dataclass
class LLMOutcome:
    model: str
    task: str
    role: str
    status: str  # saved | skipped | limited
    metrics: dict[str, float] | None = None
    invalid_rate: float | None = None
    usage: dict[str, float] | None = None
    run_id: str | None = None
    reason: str | None = None

    def __str__(self) -> str:
        head = f"{self.model:<22} {self.task:<11} {self.role:<7}"
        if self.status == "skipped":
            return f"{head} skip: {self.reason}"
        m = (
            " / ".join(f"{k}={v:.2f}" for k, v in (self.metrics or {}).items())
            or "no local metrics"
        )
        u = self.usage or {}
        n = max(1.0, u.get("examples", 1))
        tail = (
            f" invalid={100 * (self.invalid_rate or 0):.1f}% tok/ex in={u.get('input_tokens', 0) / n:.0f} "
            f"out={u.get('output_tokens', 0) / n:.0f} lat={u.get('latency_s_mean', 0):.1f}s "
            f"req={u.get('requests', 0):.0f} cache={u.get('cache_hits', 0):.0f}"
        )
        where = f" | saved {self.run_id}" if self.run_id else " | (limit: not saved)"
        return f"{head} → {m}{tail}{where}"


def _aggregate(results: list[ExampleResult]) -> dict[str, float]:
    total = {
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "requests": 0.0,
        "cache_hits": 0.0,
        "latency_s": 0.0,
    }
    for r in results:
        for k in total:
            total[k] += r.usage.get(k, 0)
    calls = total["requests"] + total["cache_hits"]
    return {
        **{k: v for k, v in total.items() if k != "latency_s"},
        "latency_s_mean": total["latency_s"] / calls if calls else 0.0,
        "examples": float(len(results)),
    }


async def _run_task(
    model, task, examples, cfg, cache, call_fn, progress
) -> list[ExampleResult]:
    graph = build_graph(model, task, call_fn, cache, cfg)
    results: list[ExampleResult] = []
    for i in range(
        0, len(examples), CHUNK
    ):  # chunks → progress output and resumability via cache
        results += await run_examples(graph, examples[i : i + CHUNK], cfg.concurrency)
        if progress:
            agg = _aggregate(results)
            progress(
                f"  {model} {task}: {len(results)}/{len(examples)} cache={agg['cache_hits']:.0f} "
                f"invalid={sum(r.invalid for r in results)} errors={sum(r.error is not None for r in results)}"
            )
    failed = [i for i, r in enumerate(results) if r.error is not None]
    if failed:  # transient cloud failures: one more pass at half concurrency before marking invalid
        if progress:
            errors = Counter(results[i].error.split(":")[0] for i in failed)
            progress(
                f"  {model} {task}: retrying {len(failed)} failed calls ({dict(errors)})"
            )
        again = await run_examples(
            graph, [examples[i] for i in failed], max(1, cfg.concurrency // 2)
        )
        for i, r in zip(failed, again, strict=True):
            results[i] = r
    return results


def run_llm(
    models: list[str] | None = None,
    tasks: list[TaskName | str] | None = None,
    roles: list[Role | str] | None = None,
    limit: int | None = None,
    justification: str | None = None,
    config: LLMConfig | None = None,
    data_config: DataConfig | None = None,
    results_dir: Path | str = RESULTS_DIR,
    call_factory: Callable | None = None,
    check_catalog: bool = True,
    on_outcome: Callable[[LLMOutcome], None] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[LLMOutcome]:
    cfg = config or load_llm_config()
    models = models or list(cfg.models)
    tasks = [TaskName(t) for t in (tasks or [TaskName.NLI, TaskName.DANET])]
    roles = [Role(r) for r in (roles or [Role.TUNE])]
    if check_catalog:
        available = set(list_cloud_models(cfg))
        missing = [m for m in models if m not in available]
        if missing:
            raise ValueError(f"Модели нет в каталоге Ollama Cloud: {missing}")
    cache = ResponseCache(cfg.cache_path)
    outcomes: list[LLMOutcome] = []

    def emit(o: LLMOutcome) -> None:
        outcomes.append(o)
        if on_outcome:
            on_outcome(o)

    for model in models:
        if call_factory:
            call_fn = call_factory(model)
        else:
            chat = make_chat(model, cfg)
            call_fn = lambda messages, chat=chat: call(chat, messages, cfg.http_retries)  # noqa: E731
        for task in tasks:
            if task not in LLM_TASKS:
                for role in roles:
                    emit(
                        LLMOutcome(
                            model,
                            task,
                            role,
                            "skipped",
                            reason=f"нет промпта для {task}",
                        )
                    )
                continue
            for role in roles:
                if role not in ROLE_TABLE[task] or role is Role.TRAIN:
                    emit(
                        LLMOutcome(
                            model,
                            task,
                            role,
                            "skipped",
                            reason=f"роль {role} недоступна для {task}",
                        )
                    )
                    continue
                examples = get_role(task, role, data_config)
                if limit:
                    examples = examples[:limit]
                results = asyncio.run(
                    _run_task(model, task, examples, cfg, cache, call_fn, progress)
                )
                preds = [
                    Prediction(
                        id=r.id, prediction=r.label, invalid=r.invalid, raw=r.raw
                    )
                    for r in results
                ]
                usage = _aggregate(results)
                usage["call_errors"] = float(sum(r.error is not None for r in results))
                invalid_rate = sum(p.invalid for p in preds) / len(preds)
                if limit:
                    metrics = None
                    if role is not Role.SUBMIT:
                        gold = {e.id: e.label for e in examples}
                        acc = (
                            100
                            * sum(gold[p.id] == p.prediction for p in preds)
                            / len(preds)
                        )
                        metrics = {"acc": acc}
                    emit(
                        LLMOutcome(
                            model, task, role, "limited", metrics, invalid_rate, usage
                        )
                    )
                    continue
                try:
                    run = save_run(
                        task,
                        role,
                        preds,
                        approach=APPROACH,
                        model=model,
                        params=run_params(cfg),
                        usage={k: v for k, v in usage.items() if k != "examples"},
                        justification=justification if role is Role.FINAL else None,
                        config=data_config,
                        results_dir=results_dir,
                    )
                except FinalRunExistsError:
                    emit(
                        LLMOutcome(
                            model,
                            task,
                            role,
                            "skipped",
                            reason="финальный прогон уже есть — повтор только с --justification",
                        )
                    )
                    continue
                emit(
                    LLMOutcome(
                        model,
                        task,
                        role,
                        "saved",
                        run.meta.metrics,
                        invalid_rate,
                        usage,
                        run.meta.run_id,
                    )
                )
    cache.close()
    return outcomes


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def metrics(task, preds):
    labels = LABELS[task]
    if not preds or any(r["gold"] is None for r in preds):
        return None
    matrix = {str(a): {str(b): 0 for b in labels} for a in labels}
    for r in preds:
        matrix[str(r["gold"])][str(r["prediction"])] += 1
    scores = {}
    for a in map(str, labels):
        tp = matrix[a][a]
        support = sum(matrix[a].values())
        predicted = sum(matrix[b][a] for b in matrix)
        p = tp / predicted if predicted else 0
        rec = tp / support if support else 0
        scores[a] = dict(
            precision=100 * p,
            recall=100 * rec,
            f1=200 * p * rec / (p + rec) if p + rec else 0,
            support=support,
        )
    return dict(
        acc=100 * sum(r["gold"] == r["prediction"] for r in preds) / len(preds),
        classes=scores,
        confusion=matrix,
        macro_f1=sum(v["f1"] for v in scores.values()) / len(scores),
    )


def params(cfg, model, dc):
    p = dict(
        model=model,
        model_revision=cfg.model_revision,
        base_url=cfg.base_url,
        generation=vars(cfg.generation),
        prompt_version=cfg.prompt_version,
        chat_extra_body=cfg.chat_extra_body,
        format_retries=cfg.format_retries,
        fallback=cfg.fallback,
        data_commit=dc["source"]["commit"],
        data_manifest_hash=digest(dc["files"]),
        runner_version="0.4.0",
    )
    if cfg.retrieval:
        r = {k: v for k, v in vars(cfg.retrieval).items() if k != "index_dir"}
        if r["mode"] in ("knowledge", "hybrid"):
            r["knowledge_sha256"] = sha(r["knowledge_path"])
            r["manifest_sha256"] = sha(
                Path(r["knowledge_path"]).with_suffix(".manifest.json")
            )
        p["retrieval"] = r
    return p


async def execute(cfg, model, task, es, builder, logs, p):
    dbpath = Path(cfg.cache_path)
    dbpath.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(dbpath)
    db.execute(
        "CREATE TABLE IF NOT EXISTS responses_v3 (key TEXT PRIMARY KEY, content TEXT NOT NULL, usage TEXT NOT NULL, latency REAL NOT NULL)"
    )
    db.commit()
    chat = RemoteChat(cfg.chat_client, model, cfg.generation, cfg.chat_extra_body)
    sem = asyncio.Semaphore(cfg.concurrency)
    done = 0

    async def one(e):
        nonlocal done
        async with sem:
            messages = builder(task, e)
            raw = ""
            label = None
            usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "requests": 0,
                "cache_hits": 0,
                "latency_s": 0.0,
            }
            for attempt in range(cfg.format_retries + 1):
                key = digest([p, messages])
                row = db.execute(
                    "SELECT content,usage,latency FROM responses_v3 WHERE key=?", (key,)
                ).fetchone()
                if row:
                    raw, u, latency = row
                    u = json.loads(u)
                    usage["cache_hits"] += 1
                else:
                    for retry in range(cfg.http_retries + 1):
                        start = time.monotonic()
                        try:
                            response = await chat.ainvoke(messages)
                            break
                        except RemoteError as ex:
                            if (
                                ex.status_code
                                not in (408, 409, 425, 429, 500, 502, 503, 504)
                                or retry == cfg.http_retries
                            ):
                                raise
                            await asyncio.sleep(min(2**retry, 16))
                    latency = time.monotonic() - start
                    raw = response.content
                    u = response.usage_metadata
                    usage["requests"] += 1
                    db.execute(
                        "INSERT OR REPLACE INTO responses_v3 VALUES (?,?,?,?)",
                        (key, raw, json.dumps(u), latency),
                    )
                    db.commit()
                for k in ("input_tokens", "output_tokens"):
                    usage[k] += u.get(k, 0)
                usage["latency_s"] += latency
                label = parse(task, raw)
                if label is not None:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    correction(task),
                ]
            invalid = label is None
            if invalid:
                label = cfg.fallback[task]
            if label not in LABELS[task]:
                raise ValueError("Invalid configured fallback")
            done += 1
            if done % 25 == 0 or done == len(es):
                print(f"{model} {task}: {done}/{len(es)}", flush=True)
            return dict(
                id=e.id,
                prediction=label,
                gold=e.label,
                invalid=invalid,
                raw=raw,
                usage=usage,
                **logs.get(e.id, {}),
            )

    try:
        # gather in chunks: on fatal HTTP errors cancel all pending tasks before closing SQLite
        out = []
        for i in range(0, len(es), 50):
            tasks = [asyncio.create_task(one(e)) for e in es[i : i + 50]]
            try:
                out.extend(await asyncio.gather(*tasks))
            except BaseException:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        return out
    finally:
        db.close()


def run(cfg, task, role, dc, results="results", limit=None, justification=None):
    if not cfg.models:
        raise ValueError("Set OPENAI_MODEL in .env or --model")
    if cfg.prompt_version != "v1":
        raise ValueError("Only prompt v1 is implemented")
    if role not in ("tune", "final", "submit"):
        raise ValueError("Invalid role")
    if limit is not None and (limit < 1 or role != "tune"):
        raise ValueError("--limit is only available on tune")
    es = get_role(task, role, dc)
    if limit:
        es = es[:limit]
    if not es:
        raise ValueError("No examples")
    available = cfg.chat_client.models()
    if any(m not in available for m in cfg.models):
        raise ValueError(
            f"Chat model not in catalog: {cfg.models}; available: {available}"
        )
    root = Path(results)
    outputs = []
    if cfg.retrieval:
        if (
            cfg.retrieval.embedding_provider == "openai"
            and cfg.retrieval.embedding_model not in cfg.embedding_client.models()
        ):
            raise ValueError("Embedding model not found in catalog")
        builder, logs = prepare_builder(task, es, cfg, dc, print)
    else:
        builder, logs = build_messages, {}
    for model in cfg.models:
        p = params(cfg, model, dc)
        ch = digest(p)
        if role == "final" and not (justification and justification.strip()):
            for f in (root / "runs").glob("*/meta.json"):
                m = json.loads(f.read_text())
                if (m["task"], m["role"], m["config_hash"]) == (task, role, ch):
                    raise ValueError(
                        "Final already exists for this config; use --justification only for a documented repeat"
                    )
        preds = asyncio.run(execute(cfg, model, task, es, builder, logs, p))
        met = metrics(task, preds)
        invalid = sum(r["invalid"] for r in preds) / len(preds)
        print(
            f"Accuracy: {met['acc']:.2f}%"
            if met
            else "No gold labels; predictions only",
            flush=True,
        )
        rid = (
            datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            + "_"
            + task
            + "_"
            + role
            + "_"
            + ch[:8]
            + "_"
            + uuid.uuid4().hex[:6]
        )
        path = root / ("smoke" if limit else "runs") / rid
        path.mkdir(parents=True)
        totals = {k: sum(r["usage"][k] for r in preds) for k in preds[0]["usage"]}
        with (path / "preds.jsonl").open("w", encoding="utf-8") as f:
            for r in preds:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # A label-only export with the official input ID/label field names; not an automatic website upload.
        idfield, labelfield = {
            "RuMedNLI": ("pairID", "gold_label"),
            "RuMedDaNet": ("pairID", "answer"),
            "RuMedTest": ("idx", "answer"),
        }[task]
        with (path / (task + ".jsonl")).open("w", encoding="utf-8") as f:
            for r in preds:
                f.write(
                    json.dumps(
                        {idfield: r["id"], labelfield: r["prediction"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        meta = {
            "run_id": rid,
            "task": task,
            "role": role,
            "model": model,
            "approach": "llm-" + (cfg.retrieval.mode if cfg.retrieval else "zero-shot"),
            "config_hash": ch,
            "params": p,
            "n_examples": len(preds),
            "metrics": met,
            "invalid_rate": invalid,
            "usage": totals,
            "justification": justification,
            "limited": bool(limit),
        }
        dump(path / "meta.json", meta)
        print(f"Saved: {path}", flush=True)
        outputs.append(path)
    return outputs
