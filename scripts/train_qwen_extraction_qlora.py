"""QLoRA fine-tuning & held-out benchmark evaluation for Qwen2.5 KG extraction.

Designed for Colab T4 (16 GB VRAM) using Qwen2.5-3B-Instruct (or 7B-Instruct),
and also supports Qwen2.5-1.5B/0.5B-Instruct on a local 4 GB RTX 2050 GPU.

Dependencies (install inside Colab / training venv — NOT inside Render container):
    pip install -U torch transformers peft bitsandbytes trl accelerate datasets

Usage:
    python scripts/train_qwen_extraction_qlora.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --data-dir data/extraction_distill \
        --out-dir outputs/qwen_extraction_lora \
        --epochs 2 --max-seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

RELATION_VOCAB = {
    "executive_of", "board_member_of", "subsidiary_of", "parent_of",
    "supplier_to", "customer_of", "competitor_of", "operates_in",
    "acquired", "invested_in", "reports_metric", "exposed_to", "mentions",
}
ALLOWED_LABELS = {"Company", "Person", "Event", "Industry", "Metric"}


def parse_json_array(text: str) -> tuple[list[dict[str, Any]] | None, bool]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed, True
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    return parsed, True
            except json.JSONDecodeError:
                pass
    return None, False


def triplet_set(items: list[dict[str, Any]]) -> tuple[set[tuple[str, str, str]], int, int]:
    """Return (canonical triplet set, valid_count, invalid_count)."""
    out: set[tuple[str, str, str]] = set()
    valid = 0
    invalid = 0
    for item in items:
        try:
            s_name = str(item["source"]["name"]).strip().lower()
            s_lbl = str(item["source"]["label"]).strip()
            t_name = str(item["target"]["name"]).strip().lower()
            t_lbl = str(item["target"]["label"]).strip()
            rel = str(item["relation"]).strip()
            if s_name and t_name and s_lbl in ALLOWED_LABELS and t_lbl in ALLOWED_LABELS and rel in RELATION_VOCAB:
                out.add((s_name, rel, t_name))
                valid += 1
            else:
                invalid += 1
        except Exception:
            invalid += 1
    return out, valid, invalid


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_model(model: Any, tokenizer: Any, test_rows: list[dict[str, Any]], max_new_tokens: int = 512) -> dict[str, Any]:
    import torch

    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    json_ok = 0
    tp = fp = fn = 0
    total_valid = total_invalid = 0
    neg_total = neg_correct = 0
    latencies: list[float] = []

    try:
        for row in test_rows:
            prompt_msgs = row["messages"][:2]
            gold_items = row.get("triplets", [])
            gold_set, _, _ = triplet_set(gold_items)

            text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            latencies.append(time.perf_counter() - t0)
            gen = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            parsed, ok = parse_json_array(gen)
            if ok and parsed is not None:
                json_ok += 1
                pred_set, v_cnt, inv_cnt = triplet_set(parsed)
            else:
                pred_set, v_cnt, inv_cnt = set(), 0, 1
            total_valid += v_cnt
            total_invalid += inv_cnt

            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
            if not gold_set:
                neg_total += 1
                if not pred_set:
                    neg_correct += 1
    finally:
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    n = max(len(test_rows), 1)
    return {
        "n_test": len(test_rows),
        "json_validity_rate": round(json_ok / n, 4),
        "vocab_compliance_rate": round(total_valid / max(total_valid + total_invalid, 1), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "negative_empty_accuracy": round(neg_correct / max(neg_total, 1), 4) if neg_total else None,
        "mean_latency_sec": round(sum(latencies) / max(len(latencies), 1), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=Path("data/extraction_distill"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/qwen_extraction_lora"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    import inspect

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")

    # T4 (Turing, sm_75) performs best with fp16; Ampere+ (sm_80+) uses bf16
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
    )
    model.config.use_cache = False

    if args.eval_only:
        metrics = evaluate_model(model, tokenizer, test_rows[:100])
        print("BASE EVAL:", json.dumps(metrics, indent=2))
        return

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    def _to_text(rows: list[dict[str, Any]]) -> Dataset:
        return Dataset.from_dict(
            {
                "text": [
                    tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                    for r in rows
                ]
            }
        )

    train_ds = _to_text(train_rows)
    val_ds = _to_text(val_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(args.out_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "report_to": "none",
    }
    if "eval_strategy" in sft_cfg_params:
        sft_kwargs["eval_strategy"] = "epoch"
    else:
        sft_kwargs["evaluation_strategy"] = "epoch"
    if "max_length" in sft_cfg_params:
        sft_kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in sft_cfg_params:
        sft_kwargs["max_seq_length"] = args.max_seq_len
    if "dataset_text_field" in sft_cfg_params:
        sft_kwargs["dataset_text_field"] = "text"

    sft_cfg = SFTConfig(**sft_kwargs)
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": sft_cfg,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_cfg_params:
        trainer_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    adapter_dir = args.out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print("Evaluating fine-tuned Qwen vs Teacher test labels...")
    metrics = evaluate_model(model, tokenizer, test_rows[:120])
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("FINETUNED EVAL:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
