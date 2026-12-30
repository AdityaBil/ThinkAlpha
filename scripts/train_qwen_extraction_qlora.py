"""QLoRA v2 fine-tuning & held-out benchmark evaluation for Qwen2.5 KG extraction.

Key v2 upgrades over v1:
  - Completion-only loss masking (`labels = -100` on system/user prompt tokens) so 100%
    of gradient signal teaches JSON triplet extraction instead of memorizing filing prose.
  - Uses version-proof `transformers.Trainer` + custom padding collator (avoids TRL API drift).
  - Keeps `use_cache=True` during generation evaluation (5-10x faster eval on T4).
  - Reports BOTH strict exact-match F1 and normalized/fuzzy entity F1 + relation-only F1,
    plus sample gold-vs-prediction diffs inside `eval_metrics.json`.
  - Optional `--merge-and-save` writes merged fp16 weights ready for vLLM or llama.cpp GGUF.

Designed for Colab T4 (16 GB VRAM) using Qwen2.5-3B-Instruct or Qwen2.5-7B-Instruct,
and also supports Qwen2.5-1.5B/0.5B-Instruct on a local 4 GB RTX 2050 GPU.

Dependencies (inside Colab / training venv — NOT inside Render container):
    pip install -U torch transformers peft bitsandbytes accelerate datasets

Usage:
    python scripts/train_qwen_extraction_qlora.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --data-dir data/extraction_distill \
        --out-dir outputs/qwen_extraction_lora_v2 \
        --epochs 3 --lr 1.5e-4 --lora-r 32 --max-seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

RELATION_VOCAB = {
    "executive_of", "board_member_of", "subsidiary_of", "parent_of",
    "supplier_to", "customer_of", "competitor_of", "operates_in",
    "acquired", "invested_in", "reports_metric", "exposed_to", "mentions",
}
ALLOWED_LABELS = {"Company", "Person", "Event", "Industry", "Metric"}

_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "ltd", "limited",
    "llc", "plc", "co", "company", "group", "holdings", "holding",
    "ag", "sa", "nv", "se", "lp", "llp",
}


def normalize_entity(name: str) -> str:
    """Canonicalize entity names for fair fuzzy IE matching."""
    toks = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip().split()
    while toks and toks[0] in ("the", "a", "an"):
        toks.pop(0)
    while toks and toks[-1] in _LEGAL_SUFFIXES:
        toks.pop()
    return " ".join(toks)


def token_jaccard(a: str, b: str) -> float:
    sa = set(normalize_entity(a).split())
    sb = set(normalize_entity(b).split())
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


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
    """Return (canonical exact triplet set, valid_count, invalid_count)."""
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


def fuzzy_triplet_counts(
    pred_set: set[tuple[str, str, str]],
    gold_set: set[tuple[str, str, str]],
    *,
    jaccard_thresh: float = 0.5,
) -> tuple[int, int, int]:
    """Greedy 1-to-1 normalized entity + exact relation match -> (tp, fp, fn)."""
    unmatched_gold = list(gold_set)
    tp = 0
    for ps, prel, pt in pred_set:
        best_idx = -1
        best_score = 0.0
        for idx, (gs, grel, gt) in enumerate(unmatched_gold):
            if prel != grel:
                continue
            js = token_jaccard(ps, gs)
            jt = token_jaccard(pt, gt)
            if js >= jaccard_thresh and jt >= jaccard_thresh:
                score = js + jt
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx >= 0:
            tp += 1
            unmatched_gold.pop(best_idx)
    fp = len(pred_set) - tp
    fn = len(unmatched_gold)
    return tp, fp, fn


def relation_counts(
    pred_set: set[tuple[str, str, str]],
    gold_set: set[tuple[str, str, str]],
) -> tuple[int, int, int]:
    pc = Counter(rel for _, rel, _ in pred_set)
    gc = Counter(rel for _, rel, _ in gold_set)
    tp = sum((pc & gc).values())
    fp = sum(pc.values()) - tp
    fn = sum(gc.values()) - tp
    return tp, fp, fn


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return round(prec, 4), round(rec, 4), round(f1, 4)


def mask_prompt_labels(input_ids: list[int], prompt_len: int) -> list[int]:
    """Mask all system/user prompt tokens with -100 so loss applies strictly to assistant JSON."""
    cut = max(0, min(prompt_len, len(input_ids)))
    return [-100] * cut + list(input_ids[cut:])


def build_masked_dataset(tokenizer: Any, rows: list[dict[str, Any]], max_seq_len: int = 2048) -> list[dict[str, list[int]]]:
    """Tokenize ChatML rows with completion-only labels; preserves assistant target intact."""
    encoded: list[dict[str, list[int]]] = []
    for row in rows:
        msgs = row["messages"]
        prompt_text = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) <= len(prompt_ids):
            continue
        resp_ids = full_ids[len(prompt_ids) :]
        # If the combined sequence exceeds max_seq_len, trim the tail of the user context
        # while keeping the system prompt header + full assistant JSON answer intact.
        if len(full_ids) > max_seq_len:
            budget = max_seq_len - len(resp_ids)
            if budget < 128:
                continue
            head = min(160, budget // 3)
            tail = budget - head
            prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
            full_ids = prompt_ids + resp_ids
        labels = mask_prompt_labels(full_ids, len(prompt_ids))
        encoded.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    return encoded


class CompletionPadCollator:
    """Dynamic batch padding collator preserving -100 ignore index on labels."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn_masks, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attn_masks.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_model(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    max_new_tokens: int = 512,
    sample_limit: int = 8,
) -> dict[str, Any]:
    import torch

    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    json_ok = 0
    tp = fp = fn = 0
    ftp = ffp = ffn = 0
    rtp = rfp = rfn = 0
    total_valid = total_invalid = 0
    neg_total = neg_correct = 0
    latencies: list[float] = []
    samples: list[dict[str, Any]] = []

    try:
        for idx, row in enumerate(test_rows):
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

            a, b, c = fuzzy_triplet_counts(pred_set, gold_set)
            ftp += a
            ffp += b
            ffn += c

            ra, rb, rc = relation_counts(pred_set, gold_set)
            rtp += ra
            rfp += rb
            rfn += rc

            if not gold_set:
                neg_total += 1
                if not pred_set:
                    neg_correct += 1

            if idx < sample_limit:
                samples.append(
                    {
                        "ticker": row.get("ticker"),
                        "gold": sorted(list(gold_set))[:6],
                        "pred": sorted(list(pred_set))[:6],
                        "json_ok": ok,
                    }
                )
    finally:
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache

    prec, rec, f1 = _prf(tp, fp, fn)
    f_prec, f_rec, f_f1 = _prf(ftp, ffp, ffn)
    r_prec, r_rec, r_f1 = _prf(rtp, rfp, rfn)
    n = max(len(test_rows), 1)
    return {
        "n_test": len(test_rows),
        "json_validity_rate": round(json_ok / n, 4),
        "vocab_compliance_rate": round(total_valid / max(total_valid + total_invalid, 1), 4),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "norm_precision": f_prec,
        "norm_recall": f_rec,
        "norm_f1": f_f1,
        "relation_precision": r_prec,
        "relation_recall": r_rec,
        "relation_f1": r_f1,
        "negative_empty_accuracy": round(neg_correct / max(neg_total, 1), 4) if neg_total else None,
        "mean_latency_sec": round(sum(latencies) / max(len(latencies), 1), 3),
        "predictions_sample": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=Path("data/extraction_distill"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/qwen_extraction_lora_v2"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--merge-and-save", action="store_true", help="Also merge LoRA into fp16 base weights for vLLM/GGUF export")
    args = ap.parse_args()

    import inspect
    import math

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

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
        metrics = evaluate_model(model, tokenizer, test_rows[:120])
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

    train_enc = build_masked_dataset(tokenizer, train_rows, max_seq_len=args.max_seq_len)
    val_enc = build_masked_dataset(tokenizer, val_rows, max_seq_len=args.max_seq_len)
    print(f"Tokenized completion-masked dataset: train={len(train_enc)} | val={len(val_enc)} | test={len(test_rows)}")
    train_ds = Dataset.from_list(train_enc)
    val_ds = Dataset.from_list(val_enc)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    steps_per_epoch = max(1, math.ceil(len(train_enc) / max(args.batch_size * args.grad_accum, 1)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(args.out_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": 2,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "report_to": "none",
    }
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = 0.06
    elif "warmup_steps" in ta_params:
        ta_kwargs["warmup_steps"] = max(1, int(round(total_steps * 0.06)))
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CompletionPadCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    adapter_dir = args.out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print("Evaluating fine-tuned Qwen v2 vs Teacher test labels (with KV cache + fuzzy/relation F1)...")
    metrics = evaluate_model(model, tokenizer, test_rows[:120])
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("FINETUNED EVAL:", json.dumps(metrics, indent=2))

    if args.merge_and_save:
        merged_dir = args.out_dir / "merged_fp16"
        print(f"Merging LoRA adapter into fp16 base weights -> {merged_dir}")
        del model
        torch.cuda.empty_cache()
        from peft import PeftModel

        base_fp16 = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cpu")
        merged = PeftModel.from_pretrained(base_fp16, adapter_dir).merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        print(f"Saved merged model -> {merged_dir}")


if __name__ == "__main__":
    main()
