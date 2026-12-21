"""Separate role sections; retain all full runs, never mix test and tune."""

import json
from pathlib import Path


def report(results="results"):
    root = Path(results)
    root.mkdir(parents=True, exist_ok=True)
    runs = []
    for path in sorted((root / "runs").glob("*/rag.json")):
        meta = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))
        meta["metrics"] = json.loads(path.read_text(encoding="utf-8"))
        runs.append(meta)
    if not runs:
        raise ValueError("No completed RAG runs found")
    lines = [
        "# RuMedBench — эксперименты LLM/RAG",
        "",
        "Accuracy и F1 в процентах; Δ в п.п. относительно последнего zero-shot на том же сплите, модели и параметрах (без retrieval). Invalid учитывается с fallback.",
        "",
        "Smoke-прогоны не включены. Submit не имеет меток.",
    ]

    def base_key(m):
        return json.dumps(
            [
                m["task"],
                m["role"],
                {k: v for k, v in m["params"].items() if k != "retrieval"},
            ],
            sort_keys=True,
            ensure_ascii=False,
        )

    baselines = {
        base_key(m): m["metrics"]["acc"]
        for m in runs
        if m["approach"] == "llm-zero-shot" and m["metrics"]
    }

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    def safe(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    for role, title in [
        ("tune", "Tune / dev"),
        ("final", "Final / open test"),
        ("submit", "Submit / private_test"),
    ]:
        lines += [
            "",
            f"## {title}",
            "",
            "| Run ID | Задача | Модель | Метод | БЗ | k | Acc | Δ | Macro F1 | F1 neutral | Invalid % | N |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in runs:
            if m["role"] != role:
                continue
            r = m["params"].get("retrieval", {})
            met = m["metrics"] or {}
            acc = met.get("acc")
            b = baselines.get(base_key(m))
            kb = (
                r.get("knowledge_id", "—")
                if r.get("mode") in ("knowledge", "hybrid")
                else "—"
            )
            f = met.get("classes", {}).get("neutral", {}).get("f1")
            vals = [
                m["run_id"],
                m["task"],
                m["model"],
                m["approach"],
                kb,
                r.get("k", "—"),
                fmt(acc),
                fmt(acc - b if acc is not None and b is not None else None),
                fmt(met.get("macro_f1")),
                fmt(f),
                fmt(100 * m["invalid_rate"]),
                m["n_examples"],
            ]
            lines.append("| " + " | ".join(map(safe, vals)) + " |")
    lines += ["", "## Детали прогонов", ""]
    for m in runs:
        lines += [
            f"### {safe(m['run_id'])}",
            "",
            f"- Конфигурация: `{m['config_hash']}`; модель: `{safe(m['params']['model_revision'])}`",
            f"- Usage: `{json.dumps(m['usage'], ensure_ascii=False)}`",
            f"- Файлы: `../runs/{m['run_id']}/`",
        ]
        if m.get("justification"):
            lines.append(f"- Обоснование final: {safe(m['justification'])}")
        met = m["metrics"]
        if met:
            lines += [
                "",
                "| Класс | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
            for k, v in met["classes"].items():
                lines.append(
                    f"| {k} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['support']} |"
                )
            labels = list(met["confusion"])
            lines += [
                "",
                "Матрица ошибок (строки gold, столбцы prediction):",
                "",
                "| Gold / pred | " + " | ".join(labels) + " |",
                "|---|" + "---:|" * len(labels),
            ]
            for k in labels:
                lines.append(
                    "| "
                    + k
                    + " | "
                    + " | ".join(str(met["confusion"][k][j]) for j in labels)
                    + " |"
                )
        lines += [
            "",
            "<details><summary>Параметры</summary>",
            "",
            "```json",
            json.dumps(m["params"], ensure_ascii=False, indent=2),
            "```",
            "",
            "</details>",
            "",
        ]
    root = root / "rag"
    root.mkdir(exist_ok=True)
    md = root / "leaderboard_rag.md"
    js = root / "leaderboard_rag.json"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js.write_text(
        json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Written: {md}, {js}", flush=True)
    return md
