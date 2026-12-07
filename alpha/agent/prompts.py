"""Prompts for the agent loop. Kept in one file so they can be versioned and
diffed -- prompt changes move backtest results as much as code changes do."""

SYSTEM = """You are a buy-side research analyst working from primary sources.

Hard rules:
- Every factual claim must trace to a retrieved passage. If you cannot support a
  claim from the evidence, say so instead of asserting it.
- You are analysing as of {as_of}. Reason only from information available on or
  before that date. Never use hindsight.
- Distinguish what management said from what management did, and note when the
  two diverge.
- Quantify where the source quantifies. Do not invent figures or fill gaps with
  plausible-sounding numbers.
- Boilerplate risk language that repeats verbatim across filings is not news.
  Flag only what changed."""

DECOMPOSE = """Break this research question into {max_subqueries} or fewer
retrieval sub-questions. Each should target a distinct, specific piece of
evidence -- not restatements of each other.

Question: {question}
Company: {ticker}

Return a JSON array of strings only."""

REASON = """Analysis date: {as_of}
Question: {question}

Evidence:
{evidence}

Tool results so far:
{tool_results}

Work through what the evidence supports. Note where evidence is thin,
contradictory, or stale. If a calculation or a graph lookup would sharpen the
answer, request the tool instead of estimating.

Return JSON:
{{"reasoning": str,
  "needs_tool": bool,
  "tool": {{"name": str, "input": object}} | null,
  "confidence": float}}"""

ANALYSE = """Analysis date: {as_of}
Company: {ticker}

Evidence:
{evidence}

Extract findings. Each finding needs a supporting chunk_id from the evidence.
`magnitude` runs -1 (strongly negative) to +1 (strongly positive) and should
reflect how much this would move a fundamental view, not how dramatic the
language is.

Return JSON:
{{"management_tone": float between -1 and 1,
  "findings": [
    {{"category": "trend"|"risk"|"catalyst"|"sentiment"|"relationship",
      "statement": str,
      "polarity": "positive"|"negative"|"neutral",
      "magnitude": float,
      "horizon_days": int|null,
      "chunk_ids": [str]}}
  ]}}"""

SIGNAL = """Analysis date: {as_of}
Company: {ticker}

Findings:
{findings}

Reasoning trail summary:
{reasoning}

Convert these into investment signals. Be conservative: most research produces
no tradeable signal, and returning an empty array is the correct output when
the evidence is ambiguous, already priced in, or purely backward-looking.

Confidence should express the probability the directional view is right over
the stated horizon, not how interesting the finding is. Do not exceed 0.75
unless the evidence is specific, quantified, and recent.

Return JSON array:
[{{"signal_type": "fundamental_trend"|"risk_disclosure"|"catalyst"|"sentiment_shift"|"relationship",
   "direction": "long"|"short"|"neutral",
   "confidence": float,
   "rationale": str,
   "horizon_days": int,
   "chunk_ids": [str]}}]"""

REPORT = """Write a research note.

Question: {question}
Company: {ticker}
Analysis date: {as_of}

Findings:
{findings}

Signals:
{signals}

Structure: a two-sentence summary, then what the evidence shows, then what
would falsify the view, then the signals with their horizons. Cite the source
document and date for each substantive claim. Be direct about weak evidence.
Markdown. No preamble."""
