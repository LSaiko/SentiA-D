# SentiA-D

Sentiment analysis with a Claude Synthesizer for borderline cases.

## Claude role: Synthesizer

Claude receives **only non-HIGH predictions** (AMBIGUOUS 0.55–0.79, or LOW
below 0.55) and returns a plain-English explanation of *why* the case is
uncertain. HIGH (>= 0.80) is passed through with no Claude call. LOW results are
flagged for human review.

**NEVER reclassifies.** The HF model owns the label; Claude only explains.

```python
CONFIDENCE_HIGH = 0.80   # HIGH >= 0.80 | AMBIGUOUS 0.55-0.79 | LOW < 0.55
EDGE_CASE_LOW   = 0.55   # lower bound of AMBIGUOUS
```

## Chart palette (mirrors grr-analysis-tool)

```python
POSITIVE_COLOR = "#22c55e"  # green-500
NEGATIVE_COLOR = "#ef4444"  # red-500
NEUTRAL_COLOR  = "#94a3b8"  # slate-400
EDGE_COLOR     = "#f59e0b"  # amber-500
```

## Claude API contract

- model: `claude-sonnet-5` (matches `src/claude_synthesizer.py`)
- max_tokens: 300
- response_format: JSON `{ explanation, confidence_note, suggestion }`

## Layout

- `src/inference.py` — HF pipeline wrapper
- `src/claude_synthesizer.py` — Synthesizer role
- `src/metrics.py` — classification metrics
- `src/schemas.py` — Pydantic v2 models
- `app/dashboard.py` — Streamlit entry point (opt-in "Explain with Claude" button; needs `ANTHROPIC_API_KEY`)
