"""Pinned official public data; no site dev/test confusion."""

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import yaml

TASKS = ("RuMedNLI", "RuMedDaNet", "RuMedTest")
LABELS = {
    "RuMedNLI": ("entailment", "contradiction", "neutral"),
    "RuMedDaNet": ("да", "нет"),
    "RuMedTest": (1, 2, 3, 4),
}
ROLES = {"train": "train", "tune": "dev", "final": "test", "submit": "private_test"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path="configs/data.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def path_for(cfg, spec):
    return (
        Path(cfg["data_dir"])
        / cfg["source"]["commit"]
        / Path(spec["path"]).relative_to("data")
    )


def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def example(task, row, split):
    if task == "RuMedNLI":
        d = {
            "id": str(row["pairID"]),
            "premise": row["ru_sentence1"],
            "hypothesis": row["ru_sentence2"],
            "label": row.get("gold_label"),
        }
    elif task == "RuMedDaNet":
        d = {
            "id": str(row["pairID"]),
            "context": row["context"],
            "question": row["question"],
            "label": row.get("answer"),
        }
    else:
        d = {
            "id": str(row["idx"]),
            "question": row["question"],
            "options": tuple(row[str(i)] for i in range(1, 5)),
            "label": None
            if split == "private_test" or row.get("answer") is None
            else int(row["answer"]),
        }
    texts = [v for k, v in d.items() if k not in ("label", "options")] + list(
        d.get("options", ())
    )
    if any(not isinstance(v, str) or not v.strip() for v in texts):
        raise ValueError(f"Invalid empty/non-text field: {task}/{split}")
    if split == "private_test":
        d["label"] = None
    elif d["label"] not in LABELS[task]:
        raise ValueError(f"Invalid label: {task}/{split}/{d['id']}")
    return SimpleNamespace(task=task, split=split, **d)


def verified(cfg, spec, path=None):
    p = Path(path) if path else path_for(cfg, spec)
    if sha(p) != spec["sha256"]:
        raise ValueError(f"SHA256 mismatch: {p}")
    rows = jsonl(p)
    if len(rows) != spec["rows"]:
        raise ValueError(f"Row count mismatch: {p}")
    examples = [example(spec["task"], r, spec["split"]) for r in rows]
    if len({e.id for e in examples}) != len(examples):
        raise ValueError(f"Duplicate IDs: {p}")
    return examples


def download(cfg, force=False, task=None):
    for s in cfg["files"]:
        if task and s["task"] != task:
            continue
        p = path_for(cfg, s)
        if p.is_file() and not force and sha(p) == s["sha256"]:
            verified(cfg, s)
            print(f"verified (cached): {p}", flush=True)
            continue
        url = f"{cfg['source']['base_url']}/{cfg['source']['commit']}/{s['path']}"
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=p.parent, suffix=".part")
        try:
            print(f"downloading {url}", flush=True)
            with (
                os.fdopen(fd, "wb") as out,
                urllib.request.urlopen(url, timeout=120) as resp,
            ):
                while chunk := resp.read(65536):
                    out.write(chunk)
            verified(cfg, s, name)
            os.replace(name, p)
        finally:
            Path(name).unlink(missing_ok=True)
        print(f"OK: {p} ({s['rows']})", flush=True)


def load_split(cfg, task, split):
    spec = next(
        (s for s in cfg["files"] if s["task"] == task and s["split"] == split), None
    )
    if spec is None:
        raise ValueError(f"{task}: split {split} unavailable")
    p = path_for(cfg, spec)
    if not p.exists():
        raise FileNotFoundError(f"{p}; run medbench data download first")
    return verified(cfg, spec)


def fingerprint(e):
    import unicodedata

    def norm(x):
        return " ".join(
            unicodedata.normalize("NFC", x).lower().replace("ё", "е").split()
        )

    fields = (
        (e.premise, e.hypothesis)
        if e.task == "RuMedNLI"
        else (e.context, e.question)
        if e.task == "RuMedDaNet"
        else (e.question, *e.options)
    )
    return hashlib.sha1(
        "␟".join((e.task, *(norm(x) for x in fields))).encode()
    ).hexdigest()


def get_role(task, role, cfg):
    if task == "RuMedTest" and role != "submit":
        raise ValueError("RuMedTest only supports submit (no gold labels)")
    es = load_split(cfg, task, ROLES[role])
    if role in ("train", "tune"):
        final = {fingerprint(e) for e in load_split(cfg, task, "test")}
        kept = [e for e in es if fingerprint(e) not in final]
        expected = cfg.get("known_overlaps", {}).get(task, {}).get(role, 0)
        if len(es) - len(kept) != expected:
            raise ValueError(
                f"Unexpected overlap {task}/{role}: {len(es) - len(kept)} != {expected}"
            )
        return kept
    if role == "final":
        for r in ("train", "tune"):
            get_role(task, r, cfg)
    return es
