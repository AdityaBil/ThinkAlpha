"""FinBERT sentiment scoring backend.

Evaluates financial sentiment from chunk text using ProsusAI/finbert.
Outputs findings matching alpha.schemas.Finding and attaches evidence chunks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from alpha.analysis.financial import build_evidence
from alpha.schemas import Chunk, Finding

if TYPE_CHECKING:
    from alpha.config import Settings


class FinBERTSentimentAnalyzer:
    """FinBERT sentiment analysis for financial text chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        from alpha.config import get_settings

        self._s = settings or get_settings()
        self.model_name = (
            model_name
            or getattr(self._s, "finbert_model", None)
            or "ProsusAI/finbert"
        )
        self.device = device
        self._tokenizer: Any = None
        self._model: Any = None

    def _load_model(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as err:
                raise ImportError(
                    "transformers is required for FinBERTSentimentAnalyzer. "
                    "Install it via: pip install transformers torch"
                ) from err
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            if self.device:
                self._model.to(self.device)
            self._model.eval()
        return self._tokenizer, self._model

    def score_texts(
        self, texts: list[str], batch_size: int = 32, strict: bool = False
    ) -> list[dict[str, float]]:
        """Compute softmax sentiment probabilities for a list of texts.

        Returns a list of dicts with keys: {'positive', 'negative', 'neutral'}.
        """
        if not texts:
            return []

        try:
            import torch
            tokenizer, model = self._load_model()
            device = next(model.parameters()).device
            id2label = {i: label.lower() for i, label in model.config.id2label.items()}
            results: list[dict[str, float]] = []

            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inputs = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)

                with torch.no_grad():
                    outputs = model(**inputs)
                    probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()

                for row in probs:
                    res = {id2label.get(j, str(j)): float(row[j]) for j in range(len(row))}
                    results.append(res)
            return results
        except ImportError:
            if strict:
                raise
            # Fallback for offline tests or when torch/transformers is not installed
            return [self._heuristic_score(t) for t in texts]

    @staticmethod
    def _heuristic_score(text: str) -> dict[str, float]:
        """Simple deterministic fallback when heavy ML libraries are not present."""
        lower = text.lower()
        pos_words = {"growth", "expansion", "improved", "increased", "strong", "gain", "upside", "profit"}
        neg_words = {"risk", "decline", "decreased", "loss", "impairment", "weak", "downside", "headwind"}

        pos_count = sum(1 for w in pos_words if w in lower)
        neg_count = sum(1 for w in neg_words if w in lower)

        if pos_count > neg_count:
            return {"positive": 0.70, "negative": 0.10, "neutral": 0.20}
        if neg_count > pos_count:
            return {"positive": 0.10, "negative": 0.70, "neutral": 0.20}
        return {"positive": 0.15, "negative": 0.15, "neutral": 0.70}

    def analyse_chunks(
        self, chunks: list[Chunk]
    ) -> tuple[list[Finding], float, dict[str, Any]]:
        """Score a collection of chunks and return structured findings and tone."""
        if not chunks:
            return [], 0.0, {"analyzed_chunks": 0}

        texts = [c.text for c in chunks]
        scores = self.score_texts(texts)

        findings: list[Finding] = []
        magnitudes: list[float] = []

        for chunk, score in zip(chunks, scores):
            pos = score.get("positive", 0.0)
            neg = score.get("negative", 0.0)
            neu = score.get("neutral", 0.0)

            # Net polarity magnitude: pos - neg in [-1.0, 1.0]
            mag = max(-1.0, min(1.0, pos - neg))
            magnitudes.append(mag)

            polarity: Literal["positive", "negative", "neutral"]
            if pos > neg and pos > neu:
                polarity = "positive"
                top_score = pos
            elif neg > pos and neg > neu:
                polarity = "negative"
                top_score = neg
            else:
                polarity = "neutral"
                top_score = neu

            # Highlight meaningful non-neutral sentiment or high-confidence signals
            statement = (
                f"[FinBERT] {polarity.capitalize()} tone (p={top_score:.2f}, net={mag:+.2f}): "
                f"{chunk.text[:120].strip()}..."
            )
            findings.append(
                Finding(
                    category="sentiment",
                    statement=statement,
                    polarity=polarity,
                    magnitude=round(mag, 4),
                    evidence=[build_evidence(chunk)],
                )
            )

        aggregate_tone = round(sum(magnitudes) / len(magnitudes), 4) if magnitudes else 0.0
        meta = {
            "analyzed_chunks": len(chunks),
            "aggregate_tone": aggregate_tone,
            "positive_chunks": sum(1 for m in magnitudes if m > 0.1),
            "negative_chunks": sum(1 for m in magnitudes if m < -0.1),
        }
        return findings, aggregate_tone, meta
