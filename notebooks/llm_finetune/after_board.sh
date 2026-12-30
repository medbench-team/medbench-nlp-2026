#!/bin/bash
# Wait until the open-test leaderboard job exits, save whatever it wrote, then
# train one replay epoch on NLI+DaNet and score only dev.
set -u
cd /workspace-SR008.fs2/zhogov/medbench-nlp-2026
while pgrep -f "notebooks/llm_finetune/eval_leaderboard.py" >/dev/null; do
  sleep 60
done

save() {
  local preds="$1" task="$2" approach="$3" params="$4" notes="$5"
  if [[ -f "$preds" ]]; then
    uv run medbench eval save "$preds" --task "$task" --role final \
      --approach "$approach" --model Qwen/Qwen3.5-4B --params "$params" --notes "$notes" \
      || echo "SAVE FAIL $preds"
  fi
}

D=data/qwen35-4b-leaderboard
save "$D/top3.base-structured.jsonl" RuMedTop3 llm-structured configs/qwen35_4b_base_top3_structured.json "One-shot public test. Base, top-3 by label logprob."
save "$D/top3.lora-structured.jsonl" RuMedTop3 llm-lora configs/qwen35_4b_lora_top3_structured.json "One-shot public test. NLI LoRA, top-3 by label logprob."
save "$D/top3.lora-generate.jsonl" RuMedTop3 llm-lora configs/qwen35_4b_lora_top3_generate.json "One-shot public test. NLI LoRA, free generation of 3 codes."
save "$D/symptom.base-structured.jsonl" RuMedSymptomRec llm-structured configs/qwen35_4b_base_symptom_structured.json "One-shot public test. Base, top-3 by label logprob."
save "$D/symptom.lora-structured.jsonl" RuMedSymptomRec llm-lora configs/qwen35_4b_lora_symptom_structured.json "One-shot public test. NLI LoRA, top-3 by label logprob."
save "$D/symptom.lora-generate.jsonl" RuMedSymptomRec llm-lora configs/qwen35_4b_lora_symptom_generate.json "One-shot public test. NLI LoRA, free generation of 3 labels."
save "$D/ner.base-structured.jsonl" RuMedNER llm-structured configs/qwen35_4b_base_ner_structured.json "One-shot public test. Base, greedy tag logprob."
save "$D/ner.lora-structured.jsonl" RuMedNER llm-lora configs/qwen35_4b_lora_ner_structured.json "One-shot public test. NLI LoRA, greedy tag logprob."
save "$D/ner.lora-generate.jsonl" RuMedNER llm-lora configs/qwen35_4b_lora_ner_generate.json "One-shot public test. NLI LoRA, free generation of tags."

export HF_HOME=/workspace-SR008.fs2/zhogov/mednlp/.cache/huggingface
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
/workspace-SR008.fs2/zhogov/mednlp/.venv/bin/python notebooks/llm_finetune/continue_danet.py \
  --adapter data/qwen35-4b-nli-lora-s128/adapter \
  --nli-train data/prepared/nli_train.jsonl \
  --danet-train data/prepared/danet_train.jsonl \
  --nli-dev data/prepared/nli_tune.jsonl \
  --danet-dev data/prepared/danet_tune.jsonl \
  --output-dir data/qwen35-4b-nli-danet-lora-s128
