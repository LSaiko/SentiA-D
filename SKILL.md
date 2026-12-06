---
name: sentia-d
description: Sentiment analysis with a Claude Synthesizer that explains borderline predictions. Use when classifying text sentiment and surfacing why low-confidence (0.55–0.75) cases are ambiguous. Claude explains, never reclassifies.
---

# SentiA-D

HF sentiment pipeline classifies text. Predictions below the HIGH threshold
(AMBIGUOUS 0.55–0.79 or LOW < 0.55; HIGH >= 0.80 passes through) get routed to the Claude Synthesizer, which returns a
plain-English explanation of the ambiguity — it does **not** change the label.

## Flow

1. `inference.classify(texts)` → labels + confidences (`src/inference.py`)
2. Non-HIGH (`conf < CONFIDENCE_HIGH`, i.e. AMBIGUOUS or LOW) routed to
   `claude_synthesizer.explain(text, label, confidence)` (`src/claude_synthesizer.py`)
3. `metrics` computes accuracy/precision/recall/F1 (`src/metrics.py`)
4. `app/dashboard.py` renders results with the chart palette (see CLAUDE.md)

## Synthesizer contract

Returns JSON `{ explanation, confidence_note, suggestion }`.
Never reclassifies — the HF label is authoritative.
