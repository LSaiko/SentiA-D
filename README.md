# SentiA-D

[![CI](https://github.com/LSaiko/SentiA-D/actions/workflows/ci.yml/badge.svg)](https://github.com/LSaiko/SentiA-D/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-distilbert--sst--2-yellow)
![Claude API](https://img.shields.io/badge/Claude-Synthesizer-8A2BE2)
![Pydantic v2](https://img.shields.io/badge/pydantic-v2-f97316)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Sentiment analysis where a transformer classifies and Claude explains the borderline cases.
A pretrained HuggingFace model owns the label; when its confidence is below 0.80, Claude
explains *why* the text is ambiguous. Claude never changes the label.

> Research / portfolio project. Not a medical device. No model is trained in this repo; read
> [MODEL_CARD.md](MODEL_CARD.md) before relying on it for anything else.

## What it is

- **Classifier:** `distilbert-base-uncased-finetuned-sst-2-english` (pretrained, binary POSITIVE / NEGATIVE), loaded once per `SentimentInferencer`.
- **Synthesizer:** a Claude call (`claude-sonnet-5`, `max_tokens=300`) that returns JSON `{explanation, confidence_note, suggestion}` for non-HIGH predictions only.
- **Dashboard:** a Streamlit app with a single-text analyzer, a confidence gauge, session metrics and a history table. The edge-case band is adjustable from the sidebar.

## Architecture

```
text
  │
  ▼
SentimentInferencer.analyze        (HF distilbert, truncates at 512 tokens,
  │                                  warns above 450 words)
  ▼
InferenceResult {label, score, band, is_edge_case, word_count, char_count}
  │
  ▼
band(score)
  ├── HIGH      score >= 0.80       pass through, no Claude call
  ├── AMBIGUOUS 0.55 – 0.79         ──► Claude Synthesizer ──► ClauseInsight
  └── LOW       score <  0.55       ──► Claude Synthesizer ──► ClauseInsight
                                        + flagged for human review
```

### Routing of borderline predictions

| Band | Score | Behaviour |
|---|---|---|
| HIGH | >= 0.80 | Label returned as-is; Claude is not called |
| AMBIGUOUS | 0.55 – 0.79 | Claude explains the ambiguity |
| LOW | < 0.55 | Claude explains and the result is flagged for human review |

Thresholds are the constants `CONFIDENCE_HIGH` and `EDGE_CASE_LOW` in `src/__init__.py`.
For this binary classifier the top softmax score is always >= 0.50, so LOW only covers 0.50 – 0.54.

### Role boundary

The Synthesizer's system prompt (`SYSTEM_PROMPT` in `src/claude_synthesizer.py`) limits Claude
to explaining uncertainty. If the API call fails after 3 attempts (waits of 5 s then 10 s
between them) a fallback `ClauseInsight` is returned so the pipeline never crashes.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env        # set ANTHROPIC_API_KEY (only needed for the Synthesizer)
streamlit run app/dashboard.py
```

The first run downloads the HuggingFace checkpoint.

## Usage

```python
from src.inference import SentimentInferencer
from src.claude_synthesizer import explain, is_borderline

result = SentimentInferencer().analyze("It was fine, I guess, but the ending dragged.")
print(result.label, result.score, result.band)

if is_borderline(result.score):          # AMBIGUOUS or LOW
    insight = explain("It was fine, I guess, but the ending dragged.",
                      result.label, result.score)
    print(insight.explanation, insight.confidence_note, insight.suggestion)
```

`explain()` reads `ANTHROPIC_API_KEY` from the environment.

The Streamlit dashboard shows the band and edge-case flag for borderline results and, when
`ANTHROPIC_API_KEY` is set, an "Explain with Claude" button that calls `explain()` on demand.
Without a key the button is replaced by a hint and no network call is made.

## Evaluation

No evaluation numbers are recorded in this repo. `src/metrics.py` provides accuracy and
weighted precision / recall / F1 (via scikit-learn) and label / edge-case counts, but accuracy
on a labelled set is listed as **TODO** in [MODEL_CARD.md](MODEL_CARD.md). Domain shift is untested.

## Tests

```bash
pytest -q
```

Inference, metrics and Synthesizer tests; Claude calls are mocked. CI installs only
`pydantic scikit-learn pytest`, so the two tests that need the real HuggingFace model skip in CI
(`importorskip("transformers")`); run them locally with the full requirements.

## Layout

| Path | Role |
|------|------|
| `src/inference.py` | HF pipeline wrapper, `band()`, `is_edge_case()` |
| `src/claude_synthesizer.py` | Synthesizer: explains, never reclassifies |
| `src/metrics.py` | Classification metrics (scikit-learn) |
| `src/schemas.py` | Pydantic v2 models (`InferenceResult`, `ClauseInsight`) |
| `app/dashboard.py` | Streamlit UI |
| `MODEL_CARD.md` | Intended use, limitations, risks |
| `overview_architecture.md` | Data flow and risk view |

See [CLAUDE.md](CLAUDE.md) for the role boundary, edge-case band, and chart palette.

## Limitations

General-domain binary sentiment; non-English text and texts over 512 tokens (truncated) are out
of scope; Claude's explanations are not verified against ground truth. Not for clinical, legal or
other decision-making.

## License

MIT, see [LICENSE](LICENSE).
