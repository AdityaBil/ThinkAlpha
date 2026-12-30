"""Build a company-split teacher-student distillation dataset for knowledge-graph extraction.

Reads real documents from `data/raw_docs/*.jsonl`, filters extraction-worthy chunks using
ThinkAlpha's exact `is_extraction_worthy()` gate, runs a teacher LLM (Gemini/OpenAI/Anthropic)
with resume/checkpointing, validates every triplet against `RELATION_VOCAB` + `NodeLabel`,
and exports ticker-disjoint `train.jsonl`, `val.jsonl`, and `test.jsonl` in ChatML format
ready for Qwen2.5-Instruct QLoRA fine-tuning on Colab T4 or local GPU.

Usage:
    python scripts/build_extraction_dataset.py --limit 1500 --out data/extraction_distill
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha.config import get_settings
from alpha.knowledge.extraction import PROMPT, RELATION_VOCAB, SYSTEM, is_extraction_worthy
from alpha.llm import get_llm
from alpha.preprocessing.pipeline import Preprocessor
from alpha.schemas import DocumentMeta, NodeLabel, RawDocument

ALLOWED_LABELS = {lbl.value for lbl in NodeLabel}
ALLOWED_RELATIONS = set(RELATION_VOCAB)

# Reject vague generic teacher targets that add noise rather than entity signal
_GENERIC_ENTITY_NAMES = {
    "company", "a company", "the company", "our company", "this company",
    "ai hardware company", "tech company", "software company", "chipmaker",
    "competitor", "competitors", "a competitor", "the competitor",
    "customer", "customers", "a customer", "the customer",
    "supplier", "suppliers", "a supplier", "the supplier",
    "partner", "partners", "subsidiary", "subsidiaries", "parent company",
    "product", "products", "service", "services", "market", "industry",
    "business", "metric", "event", "management", "board", "executive",
    "executives", "investors", "shareholders", "analysts", "regulators",
    "it", "they", "them", "we", "us", "n/a", "none", "unknown", "other",
}


def _is_generic_entity(name: str) -> bool:
    low = " ".join(name.lower().strip(".,;:!?\"'()[]{}").split())
    if len(low) < 2:
        return True
    if low in _GENERIC_ENTITY_NAMES:
        return True
    # Catch patterns like "a leading software company", "unnamed supplier", etc.
    for prefix in ("a ", "an ", "the ", "certain ", "unnamed ", "undisclosed ", "major ", "leading "):
        if low.startswith(prefix) and low[len(prefix) :] in _GENERIC_ENTITY_NAMES:
            return True
    return False


def validate_triplets(raw: Any, *, filter_generic: bool = True) -> list[dict[str, Any]]:
    """Keep only schema-valid, non-empty, non-generic triplets with allowed labels and relations."""
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        src = item.get("source")
        tgt = item.get("target")
        rel = item.get("relation")
        if not isinstance(src, dict) or not isinstance(tgt, dict):
            continue
        s_name = str(src.get("name", "")).strip()
        s_label = str(src.get("label", "")).strip()
        t_name = str(tgt.get("name", "")).strip()
        t_label = str(tgt.get("label", "")).strip()
        if not s_name or not t_name:
            continue
        if filter_generic and (_is_generic_entity(s_name) or _is_generic_entity(t_name)):
            continue
        if s_label not in ALLOWED_LABELS or t_label not in ALLOWED_LABELS:
            continue
        if rel not in ALLOWED_RELATIONS:
            continue
        if s_name.lower() == t_name.lower():
            continue
        key = (s_name.lower(), rel, t_name.lower())
        if key in seen:
            continue
        seen.add(key)
        try:
            conf = float(item.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.8
        conf = round(max(0.0, min(1.0, conf)), 2)
        cleaned.append(
            {
                "source": {"name": s_name, "label": s_label},
                "relation": rel,
                "target": {"name": t_name, "label": t_label},
                "confidence": conf,
            }
        )
    return cleaned


def load_candidate_chunks(raw_docs_dir: Path, max_per_ticker: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    prep = Preprocessor(get_settings())
    candidates: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for path in sorted(raw_docs_dir.glob("*.jsonl")):
        docs: list[RawDocument] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    meta_dict = rec.get("meta") or {}
                    as_of_raw = meta_dict.get("as_of") or "2024-01-01T00:00:00Z"
                    meta = DocumentMeta(
                        doc_id=str(meta_dict.get("doc_id") or path.stem),
                        ticker=meta_dict.get("ticker") or path.stem,
                        company_name=meta_dict.get("company_name"),
                        source_type=meta_dict.get("source_type") or "news",
                        doc_type=meta_dict.get("doc_type") or "news_article",
                        source_url=meta_dict.get("source_url"),
                        as_of=datetime.fromisoformat(str(as_of_raw).replace("Z", "+00:00")),
                        language=meta_dict.get("language") or "en",
                    )
                    text = str(rec.get("text") or "").strip()
                    if len(text) >= 120:
                        docs.append(RawDocument(meta=meta, text=text, sections=rec.get("sections") or {}))
                except Exception:
                    continue
        if not docs:
            continue
        chunks = prep.run(docs)
        worthy = [c for c in chunks if is_extraction_worthy(c)]
        non_worthy = [c for c in chunks if not is_extraction_worthy(c) and len(c.text) >= 180]
        rng.shuffle(worthy)
        rng.shuffle(non_worthy)
        # Keep ~12% negative/borderline chunks so the student learns to return [] cleanly
        n_pos = max(1, int(max_per_ticker * 0.88))
        n_neg = max(0, max_per_ticker - n_pos)
        picked = worthy[:n_pos] + non_worthy[:n_neg]
        for ch in picked:
            sig = " ".join(ch.text.lower().split())[:220]
            if sig in seen_texts:
                continue
            seen_texts.add(sig)
            company = next((d.meta.company_name for d in docs if d.meta.company_name), None) or (ch.meta.ticker or path.stem)
            candidates.append(
                {
                    "chunk_id": ch.meta.chunk_id,
                    "doc_id": ch.meta.doc_id,
                    "ticker": (ch.meta.ticker or path.stem).upper(),
                    "company": company,
                    "as_of": ch.meta.as_of.astimezone(timezone.utc).isoformat(),
                    "text": ch.text[:4500],
                }
            )
    rng.shuffle(candidates)
    return candidates


def format_chat_example(rec: dict[str, Any], triplets: list[dict[str, Any]]) -> dict[str, Any]:
    user_prompt = PROMPT.format(
        relations=", ".join(RELATION_VOCAB),
        company=rec["company"],
        text=rec["text"],
    )
    return {
        "chunk_id": rec["chunk_id"],
        "ticker": rec["ticker"],
        "company": rec["company"],
        "as_of": rec["as_of"],
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(triplets, ensure_ascii=False)},
        ],
        "triplets": triplets,
    }


def split_by_ticker(examples: list[dict[str, Any]], seed: int = 42, n_trials: int = 64) -> tuple[list[dict], list[dict], list[dict]]:
    """Strict company-disjoint split (80/10/10) stratified by empty `[]` negative rate."""
    by_tkr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_tkr[ex["ticker"]].append(ex)
    tickers = sorted(by_tkr)
    n = len(tickers)
    if n < 3:
        return list(examples), [], []
    n_test = max(1, int(round(n * 0.10)))
    n_val = max(1, int(round(n * 0.10)))
    global_empty = sum(1 for ex in examples if not ex.get("triplets")) / max(len(examples), 1)
    total_rows = max(len(examples), 1)

    best_score = float("inf")
    best_split: tuple[list[dict], list[dict], list[dict]] = ([], [], [])
    for offset in range(n_trials):
        cand = list(tickers)
        random.Random(seed + offset).shuffle(cand)
        test_tkrs = set(cand[:n_test])
        val_tkrs = set(cand[n_test : n_test + n_val])
        tr, va, te = [], [], []
        for tkr, rows in by_tkr.items():
            if tkr in test_tkrs:
                te.extend(rows)
            elif tkr in val_tkrs:
                va.extend(rows)
            else:
                tr.extend(rows)
        if not tr or not va or not te:
            continue
        tr_e = sum(1 for x in tr if not x.get("triplets")) / len(tr)
        va_e = sum(1 for x in va if not x.get("triplets")) / len(va)
        te_e = sum(1 for x in te if not x.get("triplets")) / len(te)
        # Penalize empty-rate skew & split-size drift from 80/10/10
        size_err = abs(len(va) / total_rows - 0.10) + abs(len(te) / total_rows - 0.10)
        empty_err = abs(tr_e - global_empty) + abs(va_e - global_empty) + abs(te_e - global_empty)
        score = empty_err * 3.0 + size_err
        if score < best_score:
            best_score = score
            best_split = (tr, va, te)
    return best_split


def oversample_rare_relations(
    train_rows: list[dict[str, Any]],
    *,
    rare_threshold: int = 25,
    max_multiplier: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Lightly duplicate training rows carrying under-represented relations (train split only!)."""
    from collections import Counter

    rel_counts: Counter[str] = Counter(t["relation"] for r in train_rows for t in r.get("triplets", []))
    rare_rels = {rel for rel, cnt in rel_counts.items() if 0 < cnt < rare_threshold}
    if not rare_rels:
        return train_rows
    rng = random.Random(seed)
    extras: list[dict[str, Any]] = []
    for row in train_rows:
        row_rels = {t["relation"] for t in row.get("triplets", [])}
        if row_rels & rare_rels:
            for _ in range(max_multiplier - 1):
                extras.append(row)
    out = list(train_rows) + extras
    rng.shuffle(out)
    return out


def summarize_split(name: str, rows: list[dict[str, Any]]) -> str:
    from collections import Counter

    n = len(rows)
    tickers = len({r["ticker"] for r in rows})
    empty = sum(1 for r in rows if not r.get("triplets"))
    rels = Counter(t["relation"] for r in rows for t in r.get("triplets", []))
    top = ", ".join(f"{k}:{v}" for k, v in rels.most_common(5))
    return f"  {name:5s}: rows={n:4d} | tickers={tickers:3d} | empty={empty:3d} ({100*empty/max(n,1):4.1f}%) | top=[{top}]"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Qwen QLoRA KG-extraction dataset via teacher LLM.")
    ap.add_argument("--raw-docs", type=Path, default=ROOT / "data" / "raw_docs")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "extraction_distill")
    ap.add_argument("--limit", type=int, default=2000, help="Max total teacher-labeled examples")
    ap.add_argument("--max-per-ticker", type=int, default=48)
    ap.add_argument("--sleep", type=float, default=0.35, help="Throttle delay between teacher calls (s)")
    ap.add_argument("--teacher-model", type=str, default=None, help="Optional override for ALPHA_LLM_MODEL")
    ap.add_argument("--oversample-rare", action="store_true", help="Oversample rare relations in train split only")
    ap.add_argument("--rebalance-only", action="store_true", help="Clean, filter generic targets, and re-split existing labeled_cache.jsonl without calling API")
    ap.add_argument("--dry-run", action="store_true", help="Only collect candidate chunks without calling API")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "labeled_cache.jsonl"
    done_ids: set[str] = set()
    labeled: list[dict[str, Any]] = []
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cleaned = validate_triplets(rec.get("triplets", []), filter_generic=True)
                rec["triplets"] = cleaned
                rec["messages"][2]["content"] = json.dumps(cleaned, ensure_ascii=False)
                done_ids.add(rec["chunk_id"])
                labeled.append(rec)
        print(f"Loaded cache: {len(labeled)} examples (generic targets filtered).")

    if not args.rebalance_only:
        candidates = load_candidate_chunks(args.raw_docs, max_per_ticker=args.max_per_ticker)[: args.limit]
        print(f"Prepared {len(candidates)} candidate chunks across {len({c['ticker'] for c in candidates})} tickers.")
        if args.dry_run:
            return

        settings = get_settings()
        if args.teacher_model:
            settings = settings.model_copy(update={"llm_model": args.teacher_model})
        llm = get_llm(settings)
        with cache_path.open("a", encoding="utf-8") as out_fh:
            for idx, rec in enumerate(candidates, 1):
                if rec["chunk_id"] in done_ids:
                    continue
                prompt = PROMPT.format(
                    relations=", ".join(RELATION_VOCAB),
                    company=rec["company"],
                    text=rec["text"],
                )
                try:
                    raw = llm.complete(prompt, system=SYSTEM, max_tokens=1024).json(default=[])
                    triplets = validate_triplets(raw, filter_generic=True)
                    ex = format_chat_example(rec, triplets)
                    out_fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    labeled.append(ex)
                    done_ids.add(rec["chunk_id"])
                    if idx % 25 == 0 or idx == len(candidates):
                        non_empty = sum(1 for x in labeled if x["triplets"])
                        print(f"  [{idx}/{len(candidates)}] labeled={len(labeled)} (with triplets: {non_empty})")
                except Exception as exc:
                    print(f"  [WARN] chunk {rec['chunk_id']} failed: {exc}")
                if args.sleep > 0:
                    time.sleep(args.sleep)

    train, val, test = split_by_ticker(labeled)
    print("Stratified ticker-disjoint splits:")
    print(summarize_split("train", train))
    print(summarize_split("val", val))
    print(summarize_split("test", test))
    if args.oversample_rare:
        train = oversample_rare_relations(train)
        print(summarize_split("train+", train))

    for name, rows in [("train", train), ("val", val), ("test", test)]:
        p = args.out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} rows -> {p}")


if __name__ == "__main__":
    main()
