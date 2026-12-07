"""Optional LangGraph wiring over the same nodes as ResearchAgent.

Use this when you want checkpointing, streaming, or human-in-the-loop
interrupts. The business logic is not duplicated -- each LangGraph node
delegates to a ResearchAgent method.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypedDict

from alpha.agent.orchestrator import AgentState, ResearchAgent
from alpha.schemas import ReasoningTrail


class GraphState(TypedDict, total=False):
    question: str
    ticker: str | None
    as_of: datetime
    subqueries: list[str]
    state: AgentState


def build_graph(agent: ResearchAgent, checkpointer: Any = None):
    from langgraph.graph import END, StateGraph

    def init(gs: GraphState) -> GraphState:
        gs["state"] = AgentState(
            question=gs["question"], ticker=gs.get("ticker"), as_of=gs["as_of"],
            trail=ReasoningTrail(question=gs["question"]),
        )
        return gs

    def plan(gs: GraphState) -> GraphState:
        gs["subqueries"] = agent._decompose(gs["state"])
        return gs

    def retrieve(gs: GraphState) -> GraphState:
        for sq in gs.get("subqueries", []):
            agent._retrieve(gs["state"], sq)
        return gs

    def reason(gs: GraphState) -> GraphState:
        agent._reason(gs["state"])
        return gs

    def has_evidence(gs: GraphState) -> str:
        return "reason" if gs["state"].evidence else "end"

    builder = StateGraph(GraphState)
    builder.add_node("init", init)
    builder.add_node("plan", plan)
    builder.add_node("retrieve", retrieve)
    builder.add_node("reason", reason)

    builder.set_entry_point("init")
    builder.add_edge("init", "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_conditional_edges("retrieve", has_evidence, {"reason": "reason", "end": END})
    builder.add_edge("reason", END)

    return builder.compile(checkpointer=checkpointer)
