# Model Card — SentiA-D

> Research/portfolio. Not a medical device. No model is trained in this repo.

## System
| Component | Role |
|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Pretrained HuggingFace sentiment classifier (labels from the checkpoint) |
| Claude Synthesizer | Explains borderline predictions only; never changes the label; JSON `{explanation, confidence_note, suggestion}`; `max_tokens=300` |

## Routing
Three-band routing: HIGH >= 0.80 passes through; AMBIGUOUS 0.55–0.79 and LOW < 0.55 go to Claude (LOW also flagged for human review). See `overview_architecture.md`.

## Data / evaluation
Training data: the upstream checkpoint's (SST-2 per its name); not trained here. Evaluation results: **TODO**. `src/metrics.py` computes accuracy/precision/recall/F1 but no results are recorded in the repo.

## Intended use
Demonstrating a classifier + constrained-LLM explainer pattern on short English text.

## Out of scope
Clinical, legal or other decision-making; non-English text; texts over 512 tokens (truncated).

## Limitations
Binary-style sentiment from a general-domain checkpoint; domain shift untested; Claude explanations are not verified against ground truth.

## Risks (ISO 14971-style)
Misleading explanation (control: Synthesizer-only role); silent truncation (control: warning). Residual risk not quantified (**TODO**).
