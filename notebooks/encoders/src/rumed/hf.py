"""Hugging Face training loop shared by the classification and NER heads (spec 012).

fp32 always (PR #7: bf16 does not train RuBioRoBERTa; transformers v5 loads `dtype="auto"` by
default, so float32 is forced). The epoch is chosen by the task score of Overall on `tune`
(`metric_for_best_model="select"`), never by loss. torch is imported inside functions only.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable


def load_model(kind: str, checkpoint: str, revision: str, labels: list[str], seed: int):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, set_seed

    set_seed(seed)  # the new head is initialised from the seed
    cls = AutoModelForTokenClassification if kind == "token" else AutoModelForSequenceClassification
    return cls.from_pretrained(
        checkpoint, revision=revision, num_labels=len(labels), dtype=torch.float32,
        id2label=dict(enumerate(labels)), label2id={label: i for i, label in enumerate(labels)},
    )


def load_tokenizer(checkpoint: str, revision: str, add_prefix_space: bool = False):
    from transformers import AutoTokenizer

    kwargs = {"add_prefix_space": True} if add_prefix_space else {}
    try:
        return AutoTokenizer.from_pretrained(checkpoint, revision=revision, **kwargs)
    except (TypeError, ValueError):
        return AutoTokenizer.from_pretrained(checkpoint, revision=revision)


def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def fit(model, tokenizer, train_ds, dev_ds, collator, params: dict[str, Any], out_dir: Path,
        select_fn: Callable[[Any, Any], float], class_weights: list[float] | None = None) -> dict[str, Any]:
    """Train with early stopping on `select`, save the best model into `out_dir`; return stats."""
    import torch
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            weight = torch.tensor(class_weights, device=logits.device, dtype=logits.dtype)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), weight=weight)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        return {"select": select_fn(logits, eval_pred.label_ids)}

    out_dir = Path(out_dir)
    work = out_dir / "trainer"
    checkpoint = get_last_checkpoint(str(work)) if work.is_dir() and params.get("scheduler") != "cosine" else None
    if params.get("recipe") == "lora":
        from rumed.lora import attach
        model = attach(model, params)
        model.config.save_pretrained(out_dir / "base-config")
    steps_per_epoch = math.ceil(len(train_ds) / params["batch_size"])
    warmup_steps = max(1, int(steps_per_epoch * params["epochs"] * params.get("warmup_ratio", 0.0)))
    args = TrainingArguments(
        output_dir=str(work), learning_rate=params["lr"], per_device_train_batch_size=params["batch_size"],
        per_device_eval_batch_size=max(32, params["batch_size"]), num_train_epochs=params["epochs"],
        weight_decay=params.get("weight_decay", 0.0), warmup_steps=warmup_steps, lr_scheduler_type=params.get("scheduler", "linear"),
        eval_strategy="epoch", save_strategy="best" if params.get("scheduler") == "cosine" else "epoch", load_best_model_at_end=True,
        metric_for_best_model="select", greater_is_better=True, save_total_limit=1,
        restore_callback_states_from_checkpoint=True, save_only_model=params.get("scheduler") == "cosine",
        bf16=params.get("mixed_bf16", False), fp16=False, max_grad_norm=1.0, logging_steps=50, seed=params["seed"],
        data_seed=params["seed"], dataloader_num_workers=0, report_to="none", remove_unused_columns=False,
        disable_tqdm=True,  # plain log lines (loss, eval_select per epoch) instead of \r progress bars
    )
    trainer_cls = WeightedTrainer if class_weights else Trainer
    trainer = trainer_cls(
        model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds, data_collator=collator,
        compute_metrics=compute_metrics, processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=params["patience"])],
    )
    started = time.monotonic()
    if checkpoint:
        print(f"Resuming from {checkpoint}", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)
    seconds = time.monotonic() - started
    best_step = trainer.state.best_global_step
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    shutil.rmtree(work, ignore_errors=True)
    return {
        "gpu_seconds": seconds,
        "best_epoch": math.ceil(best_step / steps_per_epoch) if best_step else None,
        "best_select": trainer.state.best_metric,
        "trainer": trainer,
    }


def predict_logits(trainer_or_model, dataset, collator, batch_size: int = 64):
    """Logits for a dataset, from a live Trainer or from a model loaded off a checkpoint."""
    from transformers import Trainer, TrainingArguments

    if isinstance(trainer_or_model, Trainer):
        trainer = trainer_or_model
    else:
        args = TrainingArguments(output_dir="/tmp/rumed-predict", per_device_eval_batch_size=batch_size,
                                 report_to="none", remove_unused_columns=False, bf16=False, fp16=False,
                                 disable_tqdm=True)
        trainer = Trainer(model=trainer_or_model, args=args, data_collator=collator)
    out = trainer.predict(dataset)
    return out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions


def load_trained(kind: str, ckpt: Path):
    """Model and tokenizer saved by `fit` (fp32)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

    cls = AutoModelForTokenClassification if kind == "token" else AutoModelForSequenceClassification
    if (ckpt / "adapter_config.json").is_file():
        from peft import PeftConfig, PeftModel
        from transformers import AutoConfig

        adapter = PeftConfig.from_pretrained(str(ckpt))
        config = AutoConfig.from_pretrained(ckpt / "base-config")
        base = cls.from_pretrained(adapter.base_model_name_or_path, revision=adapter.revision,
                                   config=config, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(ckpt))
    else:
        model = cls.from_pretrained(str(ckpt), dtype=torch.float32)
    return model, AutoTokenizer.from_pretrained(str(ckpt))
