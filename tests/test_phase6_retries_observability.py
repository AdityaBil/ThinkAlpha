"""Tests for Phase 6: SEC and LLM retries, tool schemas, circuit breaker, and observability."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest

from alpha.agent.orchestrator import ResearchAgent
from alpha.agent.tools import Tool, ToolBox
from alpha.config import Settings
from alpha.ingestion.sec import SECClient
from alpha.llm import LLMResponse
from alpha.utils import get_logger, log_event, to_utc, utcnow


def test_sec_client_context_manager():
    s = Settings(sec_max_retries=2, sec_timeout_seconds=5.0)
    with SECClient(s) as client:
        assert not client._http.is_closed
    assert client._http.is_closed


def test_sec_client_retries_on_429_and_succeeds():
    s = Settings(sec_max_retries=2, sec_timeout_seconds=5.0, sec_rate_limit_per_sec=100.0)
    client = SECClient(s)

    req = httpx.Request("GET", "https://example.com/test")
    resp_429 = httpx.Response(
        status_code=429,
        request=req,
        headers={"Retry-After": "0.01"},
    )
    resp_200 = httpx.Response(
        status_code=200,
        request=req,
        text="Success content",
    )

    with patch.object(client._http, "get", side_effect=[resp_429, resp_200]) as mock_get:
        text = client.fetch("https://example.com/test")
        assert text == "Success content"
        assert mock_get.call_count == 2
    client.close()


def test_sec_client_exceeds_max_retries():
    s = Settings(sec_max_retries=2, sec_timeout_seconds=5.0, sec_rate_limit_per_sec=100.0)
    client = SECClient(s)

    req = httpx.Request("GET", "https://example.com/error")
    resp_503 = httpx.Response(status_code=503, request=req)

    with patch.object(client._http, "get", return_value=resp_503) as mock_get:
        with pytest.raises(httpx.HTTPStatusError):
            client.fetch("https://example.com/error")
        # 1 initial + 2 retries = 3 total attempts
        assert mock_get.call_count == 3
    client.close()


def test_agent_passes_tool_schemas_and_breaks_on_circuit_breaker():
    # Setup mock retriever and toolbox
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = MagicMock(chunks=[], latency_ms=10.0, graph_context=[])

    tool_called = []
    test_tool = Tool(
        name="dummy_calc",
        description="A dummy calculator",
        parameters={"type": "object", "properties": {"val": {"type": "number"}}},
        fn=lambda val: tool_called.append(val) or {"result": val * 2},
    )
    toolbox = ToolBox([test_tool])

    # LLM that keeps returning the identical tool call (loop)
    call_log = []

    class LoopingLLM:
        def complete(self, prompt, *, system=None, tools=None, max_tokens=None):
            call_log.append({"tools": tools})
            # Return same tool call continuously
            return LLMResponse(
                text='{"needs_tool": true, "tool": {"name": "dummy_calc", "input": {"val": 42}}, "reasoning": "need to calculate"}',
                tool_calls=[{"name": "dummy_calc", "input": {"val": 42}, "id": "tc1"}],
                tokens=100,
            )

    settings = Settings(agent_max_steps=10, agent_max_subqueries=1)
    agent = ResearchAgent(
        retriever=mock_retriever,
        toolbox=toolbox,
        llm=LoopingLLM(),
        settings=settings,
    )

    t0 = to_utc("2024-06-01T12:00:00Z")
    state = agent.run("Calculate Apple valuation", "AAPL", t0)

    # 1. Verify tool schemas were passed to complete()
    assert len(call_log) > 0
    assert call_log[-1]["tools"] is not None
    assert any(t["name"] == "dummy_calc" for t in call_log[-1]["tools"])

    # 2. Verify circuit breaker tripped before 10 steps!
    # Identical call called 3 times -> circuit breaker step added -> halts
    assert len(tool_called) == 2 or len(tool_called) == 3
    circuit_steps = [s for s in state.trail.steps if s.thought and "Circuit breaker tripped" in s.thought]
    assert len(circuit_steps) == 1


def test_agent_stops_on_token_budget():
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = MagicMock(chunks=[], latency_ms=5.0, graph_context=[])
    toolbox = ToolBox([])

    class HeavyTokenLLM:
        def complete(self, prompt, *, system=None, tools=None, max_tokens=None):
            return LLMResponse(
                text='{"needs_tool": false, "reasoning": "thinking...", "confidence": 0.5}',
                tokens=2000,
            )

    # Decompose uses 2000 tokens, so budget of 1500 is exceeded when entering _reason
    settings = Settings(agent_max_steps=10, agent_max_subqueries=1, agent_token_budget=1500)
    agent = ResearchAgent(
        retriever=mock_retriever,
        toolbox=toolbox,
        llm=HeavyTokenLLM(),
        settings=settings,
    )

    t0 = utcnow()
    state = agent.run("Short query", "MSFT", t0)

    budget_steps = [s for s in state.trail.steps if s.thought and "Token budget reached" in s.thought]
    assert len(budget_steps) == 1


def test_structured_logger_emits():
    logger = get_logger("test_observability")
    with patch.object(logger, "log") as mock_log:
        log_event(logger, logging.INFO, "test_event", ticker="NVDA", latency_ms=15.2)
        mock_log.assert_called_once()
        args = mock_log.call_args[0]
        assert args[0] == logging.INFO
        assert "event=test_event" in args[1]
        assert "ticker=NVDA" in args[1]
        assert "latency_ms=15.2" in args[1]
