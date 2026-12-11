import json
import sys
import types

import pytest

from src import claude_synthesizer as cs
from src.schemas import ClauseInsight

_GOOD_JSON = json.dumps({
    "explanation": "Mixed sentiment: praise followed by a complaint.",
    "confidence_note": "65% means the model is only mildly confident.",
    "suggestion": "Clarify which clause carries the writer's intent.",
})


def _install_fake_anthropic(monkeypatch, create):
    """Wire a fake `anthropic.Anthropic` whose messages.create runs `create`."""
    class _Msg:
        def __init__(self, text):
            self.content = [types.SimpleNamespace(text=text)]

    class _Client:
        def __init__(self, **kw):
            self.messages = types.SimpleNamespace(create=create)

    fake = types.ModuleType("anthropic")
    fake.Anthropic = _Client
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setattr(cs.time, "sleep", lambda *_: None)  # no real waiting
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    return _Msg


def test_borderline_band():
    # AMBIGUOUS 0.55-0.79 and LOW < 0.55 go to the Synthesizer; HIGH >= 0.80 passes through
    assert cs.is_borderline(0.55) and cs.is_borderline(0.79) and cs.is_borderline(0.54)
    assert not cs.is_borderline(0.80) and not cs.is_borderline(0.99)


def test_model_name_is_claude_sonnet_5():
    assert cs.MODEL == "claude-sonnet-5"


def test_prompt_includes_band(monkeypatch):
    seen = {}

    def create(**kw):
        seen.update(kw)
        return Msg(_GOOD_JSON)

    Msg = _install_fake_anthropic(monkeypatch, create)
    cs.explain("meh", "POSITIVE", 0.52)
    assert "Band: LOW" in seen["messages"][0]["content"]
    assert seen["model"] == "claude-sonnet-5"


def test_returns_insight_schema(monkeypatch):
    Msg = _install_fake_anthropic(monkeypatch, lambda **kw: Msg(_GOOD_JSON))
    insight = cs.explain("great but slow", "POSITIVE", 0.65)
    assert isinstance(insight, ClauseInsight)
    assert insight.explanation.startswith("Mixed sentiment")


def test_retry_on_failure(monkeypatch):
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("transient")
        return Msg(_GOOD_JSON)

    Msg = _install_fake_anthropic(monkeypatch, flaky)
    insight = cs.explain("meh", "POSITIVE", 0.6)
    assert calls["n"] == 3  # failed twice, succeeded on third
    assert insight.explanation.startswith("Mixed sentiment")


def test_full_failure_fallback(monkeypatch):
    calls = {"n": 0}

    def always_fail(**kw):
        calls["n"] += 1
        raise RuntimeError("boom")

    _install_fake_anthropic(monkeypatch, always_fail)
    insight = cs.explain("meh", "POSITIVE", 0.6)
    assert calls["n"] == cs.RETRIES
    assert "unavailable" in insight.explanation.lower()
    assert insight.confidence_note == ""


def test_explain_if_configured_skips_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cs, "explain", lambda *a: pytest.fail("must not call API"))
    assert cs.explain_if_configured("meh", "POSITIVE", 0.6) is None


def test_explain_if_configured_skips_high_confidence(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(cs, "explain", lambda *a: pytest.fail("HIGH must pass through"))
    assert cs.explain_if_configured("great", "POSITIVE", 0.95) is None


def test_explain_if_configured_calls_explain_for_borderline(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    sentinel = object()
    monkeypatch.setattr(cs, "explain", lambda *a: sentinel)
    assert cs.explain_if_configured("meh", "POSITIVE", 0.6) is sentinel
