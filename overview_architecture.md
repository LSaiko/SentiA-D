# Architecture overview — SentiA-D

## Purpose
Sentiment classification with a Claude Synthesizer that explains borderline predictions. The HF model owns the label; Claude never reclassifies. Research/portfolio; not a medical device.

## Data flow
```
text -> SentimentInferencer.analyze (distilbert-base-uncased-finetuned-sst-2-english)
     -> InferenceResult {label, score, is_edge_case, word_count, char_count}
     -> band(score): HIGH >= 0.80 | AMBIGUOUS 0.55–0.79 | LOW < 0.55
     -> is_edge_case = band != HIGH
          yes -> Claude Synthesizer -> {explanation, confidence_note, suggestion}
          no  -> pass through
     -> metrics (sklearn) + Streamlit dashboard
```

## Components
| Path | Role |
|---|---|
| `src/inference.py` | HF pipeline wrapper, loaded once; truncates at 512 tokens, warns above 450 words |
| `src/claude_synthesizer.py` | Synthesizer; `max_tokens=300`; `RETRIES = 3` attempts with exponential backoff: waits of 5 s, then 10 s between attempts (no wait after the last attempt; on total failure a fallback message is returned); role boundary is the `SYSTEM_PROMPT` constant |
| `src/metrics.py` | Accuracy / precision / recall / F1 |
| `src/schemas.py` | Pydantic v2 models |
| `app/dashboard.py` | Streamlit UI |
| `tests/` | inference, metrics, synthesizer tests |

## Confidence routing (portfolio three-band standard)
| Band | Score | Behaviour |
|---|---|---|
| HIGH | >= 0.80 | Pass through, no Claude call |
| AMBIGUOUS | 0.55–0.79 | Claude Synthesizer explains the ambiguity |
| LOW | < 0.55 | Claude Synthesizer called and the result is flagged for human review in the UI |

`band()` and `is_edge_case()` live in `src/inference.py`; thresholds are `CONFIDENCE_HIGH` and `EDGE_CASE_LOW` in `src/__init__.py`. `InferenceResult` carries a `band` field. For this binary classifier the top softmax score is always >= 0.50, so LOW covers only 0.50–0.54.

## Model name
Code and `CLAUDE.md` agree on `claude-sonnet-5` (`src/claude_synthesizer.py` is the source of truth).

## Risk view (ISO 14971-style, informal)
| Hazard | Control |
|---|---|
| Misleading explanation changes reader's trust in label | Synthesizer-only prompt; label unchanged |
| Truncated long text silently | Warning above 450 words |
| Sentiment error in any regulated use | Out of scope; informational only |

## Verification (IEC 62304 language)
Pytest tests and CI. Accuracy on a labelled set: **TODO**.
