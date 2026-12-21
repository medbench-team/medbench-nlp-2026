"""Последовательная проверка моделей Decision 3.0 через vLLM на Linux."""
import argparse
from contextlib import closing, contextmanager, suppress
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sqlite3
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
MODELS = ("d3-edge", "d3-lite", "d3-nano")
RELATIONS = {
    "entailment": "Гипотеза следует из записи.",
    "neutral": "Данных в записи недостаточно для подтверждения или опровержения гипотезы.",
    "contradiction": "Гипотеза противоречит записи.",
}
LITE_RELATIONS = {
    "entailment": "Запись подтверждает гипотезу прямо или через равнозначную клиническую формулировку.",
    "neutral": "Слов записи недостаточно: гипотеза и её отрицание совместимы с описанным случаем.",
    "contradiction": "В записи есть факт, несовместимый с гипотезой об этом пациенте в указанный момент.",
}
LITE_NLI_INSTRUCTION = (
    "Определи отношение записи к гипотезе. Учитывай синонимы, сокращения, отрицания "
    "и время события. Конкретная находка может подтверждать более общее утверждение. "
    "Различай установленный факт и возможное объяснение: последовательность событий "
    "сама по себе не доказывает причину."
)

TASKS = {
    "RuMedDaNet": ("pairID", "answer", 512),
    "RuMedNLI": ("pairID", "gold_label", 1536),
    "RuMedTest": ("idx", "answer", 397),
}


def api(base, path, payload=None, timeout=180):
    headers = {"Content-Type": "application/json"}
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(base + path, data=body, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read(1500).decode(errors='replace')}") from exc


def stop_server(proc):
    # vLLM starts GPU workers as child processes on Linux.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=15)


@contextmanager
def server(model, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        "vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "2048", "--max-num-seqs", "1",
        "--gpu-memory-utilization", "0.85", "--enforce-eager", "--language-model-only",
    ]
    print(f"Запускаю {model}. Лог: {log_path}", flush=True)
    with log_path.open("a") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM завершился с кодом {proc.returncode}. См. {log_path}")
                try:
                    models = api(base, "/v1/models", timeout=3)["data"]
                    if any(item["id"] == model for item in models):
                        break
                except (URLError, RuntimeError, TimeoutError, ConnectionError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"vLLM не запустился за 30 минут. См. {log_path}")
            yield base
        finally:
            stop_server(proc)


def question(task, row, lite_nli_v2=False):
    if task == "RuMedDaNet":
        return row["context"], {"type": "noul", "instructions": "Ответь по приведённому тексту. " + row["question"]}
    if task == "RuMedNLI":
        state = f"Запись: {row['ru_sentence1']}\nГипотеза: {row['ru_sentence2']}"
        if lite_nli_v2:
            return state, {"type": "choice", "instructions": LITE_NLI_INSTRUCTION, "criteria": LITE_RELATIONS}
        return state, {"type": "choice", "instructions": "Как гипотеза соотносится с записью?", "criteria": RELATIONS}
    return row["question"], {"type": "choice", "instructions": "Выбери один правильный ответ.",
                             "criteria": {key: row[key] for key in "1234"}}


def predict(base, model, task, row, lite_nli_v2=False):
    state, query = question(task, row, lite_nli_v2)
    answer = api(base, "/v1/systemone", {"model": model, "state": state, "questions": {"q": query}})["answers"]["q"]
    if query["type"] == "noul":
        prob = answer["noul"]
        if type(prob) not in (int, float) or not 0 <= prob <= 1:
            raise ValueError(f"Некорректная вероятность: {prob!r}")
        return "да" if prob >= 0.5 else "нет"
    if answer["choice"] not in query["criteria"]:
        raise ValueError(f"Неизвестный вариант: {answer}")
    return answer["choice"]


def dataset(folder, split):
    tasks = {}
    digest = hashlib.sha256(Path(__file__).read_bytes())
    counts = {"RuMedDaNet": 256, "RuMedNLI": 1422} if split == "dev" else {
        name: spec[2] for name, spec in TASKS.items()
    }
    for task, count in counts.items():
        id_field, label_field, _ = TASKS[task]
        raw = (folder / task / f"{split}.jsonl").read_bytes()
        digest.update(raw)
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != count or len({r[id_field] for r in rows}) != count:
            raise ValueError(f"{task}: ожидается {count} уникальных ID")
        if split == "dev":
            labels = {"да", "нет"} if task == "RuMedDaNet" else set(RELATIONS)
            if any(r.get(label_field) not in labels for r in rows):
                raise ValueError(f"{task}: неизвестная метка dev")
        tasks[task] = rows
    return tasks, digest.hexdigest()[:16]


def evaluate(db, base, model, tasks, limit, lite_nli_v2=False):
    for task, rows in tasks.items():
        id_field = TASKS[task][0]
        if limit:
            rows = rows[:limit]
        known = {r[0] for r in db.execute("SELECT id FROM predictions WHERE task=?", (task,))}
        for i, row in enumerate(rows, 1):
            item = row[id_field]
            if item not in known:
                try:
                    label = predict(base, model, task, row, lite_nli_v2)
                except Exception as exc:
                    raise RuntimeError(f"{task} {i}/{len(rows)} ID={item}: {exc}") from exc
                with db:
                    db.execute("INSERT INTO predictions VALUES (?,?,?)", (task, item, label))
            if i % 100 == 0 or i == len(rows):
                print(f"  {task} {i}/{len(rows)}", flush=True)


def archive(db, tasks, target):
    tmp = target.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for task, rows in tasks.items():
            id_field, field, _ = TASKS[task]
            predictions = dict(db.execute("SELECT id, label FROM predictions WHERE task=?", (task,)))
            with z.open(task + ".jsonl", "w") as out:
                for row in rows:
                    item = row[id_field]
                    line = json.dumps({id_field: item, field: predictions[item]}, ensure_ascii=False)
                    out.write((line + "\n").encode())
    tmp.replace(target)


def dev_report(db, tasks, model, limit):
    scores = {}
    for task, rows in tasks.items():
        id_field, label_field, _ = TASKS[task]
        rows = rows[:limit]
        predictions = dict(db.execute("SELECT id,label FROM predictions WHERE task=?", (task,)))
        correct = sum(predictions[row[id_field]] == row[label_field] for row in rows)
        accuracy = correct / len(rows)
        scores[task] = {"correct": correct, "total": len(rows), "accuracy": accuracy}
        print(f"{model} dev {task}: {correct}/{len(rows)} = {accuracy:.2%}", flush=True)
    return {"model": model, "split": "dev", "tasks": scores}


def run(args, split):
    tasks, version = dataset(args.data, split)
    directory = args.output / version
    if args.lite_nli_v2:
        directory = directory / "lite-nli-v2"
        if split == "dev":
            tasks = {"RuMedNLI": tasks["RuMedNLI"]}
    directory.mkdir(parents=True, exist_ok=True)
    failed = []
    with closing(sqlite3.connect(args.output / ".run.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise SystemExit(f"Не удалось заблокировать каталог результатов: {exc}") from exc
        for alias in args.models:
            model = "vllm-sr/" + alias
            if split == "dev":
                target = directory / f"{alias}-dev.json"
            else:
                target = directory / f"{alias}-bf16.zip"
            if target.exists():
                print(f"Готовый результат: {target}", flush=True)
                continue
            try:
                with closing(sqlite3.connect(target.with_suffix(".sqlite3"))) as db:
                    db.execute("CREATE TABLE IF NOT EXISTS predictions(task TEXT,id TEXT,label TEXT,PRIMARY KEY(task,id))")
                    with server(model, target.with_suffix(".log")) as base:
                        evaluate(db, base, model, tasks, args.limit, args.lite_nli_v2)
                    if split == "dev":
                        report = dev_report(db, tasks, model, args.limit)
                        if args.lite_nli_v2:
                            report["prompt"] = "lite-nli-v2"
                        if args.lite_nli_v2 and not args.limit:
                            metrics = report["tasks"]["RuMedNLI"]
                            # Full d3-lite baseline from the user's original MedBench dev run.
                            delta = metrics["correct"] - 981
                            metrics["delta_correct_vs_baseline"] = delta
                            metrics["delta_percentage_points"] = 100 * delta / metrics["total"]
                            print(f"К исходному 981/1422: {delta:+d} ответов, "
                                  f"{metrics['delta_percentage_points']:+.2f} п. п.")
                        if not args.limit:
                            tmp = target.with_suffix(".tmp")
                            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                            tmp.replace(target)
                    elif not args.limit:
                        archive(db, tasks, target)
                        print(f"Готовый результат: {target}", flush=True)
            except (ValueError, RuntimeError, URLError, TimeoutError, KeyError) as exc:
                print(f"{model}: {exc}", file=sys.stderr, flush=True)
                failed.append(model)
    if failed:
        raise SystemExit("Незавершённые модели: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--limit", type=int, help="Проверить первые N строк каждой задачи, сохранить прогресс без ZIP")
    parser.add_argument("--stage", choices=["dev", "test", "all"], default="all",
                        help="dev: локальная Accuracy, test: ZIP для сайта, all: оба этапа по очереди")
    parser.add_argument("--lite-nli-v2", action="store_true",
                        help="Кандидат промпта для d3-lite. На dev проверяется RuMedNLI, на test — все задачи")
    args = parser.parse_args()
    if args.lite_nli_v2 and args.models != ["d3-lite"]:
        parser.error("--lite-nli-v2 используется с --models d3-lite")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    for split in (("dev", "test") if args.stage == "all" else (args.stage,)):
        run(args, split)
