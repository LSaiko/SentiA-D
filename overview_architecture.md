# Architecture overview — SentiA-D

## Purpose
Sentiment classification with a Claude Synthesizer that explains borderline predictions. The HF model owns the label; Claude never reclassifies. Research/portfolio; not a medical device.

## Data flow
```
text -> SentimentInferencer.analyze (distilbert-base-uncased-finetuned-sst-2-english)
     -> InferenceResult {label, score, is_edge_case, word_count, char_count}
     -> is_edge_case(score)?  EDGE_CASE_LOW <= score <= EDGE_CASE_HIGH (0.55–0.75)
          yes -> Claude Synthesizer -> {explanation, confidence_note, suggestion}
          no  -> pass through
     -> metrics (sklearn) + Streamlit dashboard
```

## Components
| Path | Role |
|---|---|
| `src/inference.py` | HF pipeline wrapper, loaded once; truncates at 512 tokens, warns above 450 words |
| `src/claude_synthesizer.py` | Synthesizer; `max_tokens=300`, 3 retries; role boundary is the `SYSTEM_PROMPT` constant |
| `src/metrics.py` | Accuracy / precision / recall / F1 |
| `src/schemas.py` | Pydantic v2 models |
| `app/dashboard.py` | Streamlit UI |
| `tests/` | inference, metrics, synthesizer tests |

## Confidence routing
Current code: single borderline band 0.55–0.75. The portfolio standard is HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55. **TODO (owner decision):** align the thresholds; scores 0.76–0.79 are currently not routed to Claude and there is no LOW handling. Not changed in this docs pass.

## Known inconsistency
`CLAUDE.md` names `claude-sonnet-4-6`; `src/claude_synthesizer.py` uses `claude-sonnet-5`. **TODO:** pick one source of truth.

## Risk view (ISO 14971-style, informal)
| Hazard | Control |
|---|---|
| Misleading explanation changes reader's trust in label | Synthesizer-only prompt; label unchanged |
| Truncated long text silently | Warning above 450 words |
| Sentiment error in any regulated use | Out of scope; informational only |

## Verification (IEC 62304 language)
Pytest tests and CI. Accuracy on a labelled set: **TODO**.
