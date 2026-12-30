"""LoRA follow-up. Independent adapters, train/tune only, no access to test."""
import argparse
import json
from pathlib import Path

from rumed.config import candidate, load_task_config, run_params

MODELS = ("rubiobert", "rubert-base", "ruroberta-large", "sapbert-xlmr", "mmbert-base",
          "rubert-large", "ruelectra-large", "sbert-large-nlu-ru")
EPOCHS = {"RuMedSymptomRec": 10, "RuMedNER": 5, "RuMedTop3": 6, "RuMedNLI": 3, "RuMedDaNet": 6}
APPROACH = "encoder-lora"


def params_for(task, cand):
    defaults = load_task_config(task).defaults
    if task == "RuMedDaNet":
        defaults = dict(max_length=384, text_mode="pair", select_metric="acc", weight_decay=0.01)
    point = dict(defaults, recipe="lora", epochs=EPOCHS[task], patience=3, warmup_ratio=0.08,
                 lr=0.0003, batch_size=16 if task == "RuMedDaNet" else 32,
                 rank=16, alpha=32, dropout=0.05, mixed_bf16=True,
                 targets=["Wqkv"] if cand.key == "mmbert-base" else ["query", "value"])
    return run_params(point, 128, cand)


def attach(model, params):
    from peft import LoraConfig, TaskType, get_peft_model
    token = "TokenClassification" in type(model).__name__
    heads = ["classifier"]
    if hasattr(model, "head"):
        heads.append("head")
    if getattr(model.base_model, "pooler", None) is not None:
        heads.append("pooler")
    config = LoraConfig(task_type=TaskType.TOKEN_CLS if token else TaskType.SEQ_CLS,
                        r=params["rank"], lora_alpha=params["alpha"], lora_dropout=params["dropout"],
                        target_modules=params["targets"], modules_to_save=heads, revision=params["revision"])
    wrapped = get_peft_model(model, config, revision=params["revision"])
    wrapped.print_trainable_parameters()
    return wrapped


def train_one(task, key):
    from medbench.eval import Prediction, config_hash, list_runs, save_run
    from rumed.data import load_role
    from rumed.run import collapsed
    from rumed import hf, ner, train

    cand = candidate(key)
    params = params_for(task, cand)
    digest = config_hash(APPROACH, cand.checkpoint, params)
    out = Path("runs-ckpt/lora") / task / key / digest[:12]
    if any(m.task == task and m.role == "tune" and m.config_hash == digest for m in list_runs()):
        print("Already recorded", task, key)
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("LoRA queue requires a BF16-capable GPU")
    out.mkdir(parents=True, exist_ok=True)
    examples, dev = (load_role(task, role) for role in ("train", "tune"))
    if task == "RuMedNER":
        result = ner.train(cand, params, examples, dev, out)
    else:
        result = train.train_classifier(task, cand, params, examples, dev, out)
    predictions = result["predictions"]
    assert len(dev) == len(predictions)
    bad = collapsed(task, predictions)
    saved = save_run(task, "tune", [Prediction(id=e.id, prediction=p) for e, p in zip(dev, predictions)],
                     approach=APPROACH, model=cand.checkpoint, params=params,
                     usage={"gpu_seconds": result["gpu_seconds"], "train_examples": len(examples)},
                     notes=f"gpu={hf.gpu_name()}; best_epoch={result['best_epoch']}; collapsed={int(bad)}")
    (out / "summary.json").write_text(json.dumps(saved.meta.model_dump(mode="json"), ensure_ascii=False, indent=2))
    print("SAVED", saved.meta.run_id, saved.meta.metrics, "collapsed", bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=EPOCHS)
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    train_one(args.task, args.model)
