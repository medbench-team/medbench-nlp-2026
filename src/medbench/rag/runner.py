"""Run retrieval experiments using the repository data and evaluation contracts."""

import asyncio
import json
import sqlite3
import time
from pathlib import Path

from medbench.data import get_role
from medbench.eval import Prediction, save_run
from medbench.eval.predictions import LABELS
from medbench.eval.runs import config_hash, list_runs
from medbench.rag.litellm_remote import RemoteChat, RemoteError
from medbench.rag.prompts import build_messages, correction, parse
from medbench.rag.retrieval import digest, file_hash, prepare_builder


def metrics(task, preds):
    labels = sorted(LABELS[task])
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
        data_commit=dc.source.commit,
        data_manifest_hash=digest(dc.model_dump(mode="json")["files"]),
        runner_version="rag-v1",
    )
    if cfg.retrieval:
        r = {k: v for k, v in vars(cfg.retrieval).items() if k != "index_dir"}
        if r["mode"] in ("knowledge", "hybrid"):
            r["knowledge_sha256"] = file_hash(r["knowledge_path"])
            r["manifest_sha256"] = file_hash(
                Path(r["knowledge_path"]).with_suffix(".manifest.json")
            )
        p["retrieval"] = r
    return p


async def execute(cfg, model, task, es, builder, p):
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
                usage=usage,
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
        approach = "llm-" + (cfg.retrieval.mode if cfg.retrieval else "zero-shot")
        if role == "final" and not (justification and justification.strip()):
            key = config_hash(approach, model, p)
            if any(
                m.task == task and m.role == role and m.config_hash == key
                for m in list_runs(root)
            ):
                raise ValueError(
                    "Final already exists. Document repeats with --justification."
                )
        rows = asyncio.run(execute(cfg, model, task, es, builder, p))
        stats = metrics(task, rows)
        if stats:
            print(f"Accuracy: {stats['acc']:.2f}%")
        if limit:
            continue
        predictions = [
            Prediction(
                id=row["id"], prediction=row["prediction"], invalid=row["invalid"]
            )
            for row in rows
        ]
        saved = save_run(
            task,
            role,
            predictions,
            approach=approach,
            model=model,
            params=p,
            config=dc,
            results_dir=root,
            justification=justification,
            usage={k: sum(row["usage"][k] for row in rows) for k in rows[0]["usage"]},
        )
        # Class-level diagnostics stay separate from the shared RunMeta schema.
        (saved.path / "rag.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if logs:
            trace_dir = root / "rag" / "retrieval"
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / f"{saved.meta.run_id}.json").write_text(
                json.dumps(logs, ensure_ascii=False), encoding="utf-8"
            )
        print(f"Saved: {saved.path}")
        outputs.append(saved.path)
    return outputs
