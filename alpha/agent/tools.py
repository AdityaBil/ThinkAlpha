"""Tools the reasoning agent can call.

Every tool is a pure-ish function with a JSON schema, registered in one
place. Tools that touch data take an `as_of` and honour it -- a tool that
silently returns today's price during a 2022 backtest invalidates everything
downstream of it.
"""

from __future__ import annotations

import ast
import operator as op
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from alpha.knowledge.graph import KnowledgeGraph
from alpha.schemas import NodeLabel, RetrievalQuery
from alpha.validation.prices import PriceProvider


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


# --- calculator -----------------------------------------------------------

_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod,
}


def safe_eval(expression: str) -> float:
    """Arithmetic only. No names, no calls, no attribute access."""

    def _eval(node):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError("non-numeric constant")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return float(_eval(ast.parse(expression, mode="eval").body))


def build_tools(
    retriever=None,
    graph: KnowledgeGraph | None = None,
    prices: PriceProvider | None = None,
    as_of: datetime | None = None,
) -> list[Tool]:
    tools: list[Tool] = [
        Tool(
            name="calculator",
            description=(
                "Evaluate an arithmetic expression. Use for growth rates, margins, "
                "ratios. Example: '(4821 - 4102) / 4102 * 100'"
            ),
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            fn=lambda expression: safe_eval(expression),
        )
    ]

    if retriever is not None:
        def search_documents(query: str, ticker: str | None = None,
                             section: str | None = None, top_k: int = 8) -> list[dict]:
            rq = RetrievalQuery(
                text=query,
                tickers=[ticker] if ticker else [],
                sections=[section] if section else [],
                as_of=as_of,
                top_k=top_k,
            )
            res = retriever.retrieve(rq)
            return [
                {
                    "chunk_id": sc.chunk.meta.chunk_id,
                    "as_of": sc.chunk.meta.as_of.isoformat(),
                    "section": sc.chunk.meta.section,
                    "text": sc.chunk.text[:1500],
                    "score": round(sc.score, 5),
                }
                for sc in res.chunks
            ]

        tools.append(
            Tool(
                name="search_documents",
                description=(
                    "Search the indexed corpus of filings, transcripts, reports and "
                    "news. Only returns documents published on or before the "
                    "analysis date."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "ticker": {"type": "string"},
                        "section": {
                            "type": "string",
                            "description": "e.g. 'Item 1A', 'Item 7', 'qa'",
                        },
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
                fn=search_documents,
            )
        )

    if graph is not None:
        def query_graph(entity: str, hops: int = 1, relations: list[str] | None = None) -> list[dict]:
            node = graph.find_node(entity, NodeLabel.COMPANY) or graph.find_node(entity)
            if node is None:
                return []
            edges = graph.neighbours(node.node_id, hops=hops, as_of=as_of, relations=relations)
            return [
                {"source": e.source_id, "relation": e.relation,
                 "target": e.target_id, "as_of": e.as_of.isoformat(),
                 "confidence": e.confidence}
                for e in edges[:60]
            ]

        tools.append(
            Tool(
                name="query_graph",
                description=(
                    "Traverse the knowledge graph from an entity to find suppliers, "
                    "customers, subsidiaries, executives and competitors. Use for "
                    "second-order effects that no single document states."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string"},
                        "hops": {"type": "integer", "default": 1, "maximum": 3},
                        "relations": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["entity"],
                },
                fn=query_graph,
            )
        )

    if prices is not None:
        def get_price_history(ticker: str, lookback_days: int = 90) -> dict:
            series = prices.history(ticker, end=as_of, lookback_days=lookback_days)
            if not series:
                return {"ticker": ticker, "error": "no price data"}
            values = [p for _, p in series]
            return {
                "ticker": ticker,
                "start": series[0][0].isoformat(),
                "end": series[-1][0].isoformat(),
                "first": values[0],
                "last": values[-1],
                "return_pct": round((values[-1] / values[0] - 1) * 100, 2),
                "max": max(values),
                "min": min(values),
            }

        tools.append(
            Tool(
                name="get_price_history",
                description=(
                    "Historical price summary up to the analysis date. Never "
                    "returns data after it."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                        "lookback_days": {"type": "integer", "default": 90},
                    },
                    "required": ["ticker"],
                },
                fn=get_price_history,
            )
        )

    return tools


class ToolBox:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    @property
    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, payload: dict) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'", "available": self.names()}
        try:
            return tool.fn(**payload)
        except Exception as exc:  # surfaced to the agent so it can recover
            return {"error": f"{type(exc).__name__}: {exc}"}
