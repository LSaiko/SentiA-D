# Changelog — SentiA-D

## Unreleased (branch `docs/rebuild-readme`)
- Fix: repo and palette-credit links in `app/dashboard.py` pointed at `yang-k-calvin`; now `LSaiko/SentiA-D` and `LSaiko/grr-analysis-tool`.
- Feature: dashboard "Explain with Claude" button for borderline results via new `explain_if_configured()` / `has_api_key()` in `src/claude_synthesizer.py`; no-op (no network) without `ANTHROPIC_API_KEY` or for HIGH results. 3 new offline tests.
- Docs: rebuild `README.md` (what it is, architecture and three-band routing, quickstart, Python usage, evaluation status, tests, layout, limitations, license) in the structure of NER-ET; no evaluation numbers added because none exist in the repo.

## Unreleased (branch `docs/sentia-backoff-5-10-20`)
- Docs: `overview_architecture.md` now states the true Synthesizer retry behaviour: 3 attempts (`RETRIES = 3`), with exponential backoff waits of 5 s and 10 s between them (no wait after the last attempt). The previous text said "3 retries", which is inaccurate (3 attempts = 2 retries).
- Discrepancy flagged, code unchanged: the comment in `src/claude_synthesizer.py` reads `# 5s → 10s → 20s`, but the 20 s value is never slept because only 2 waits occur. Comment to be corrected in a future code change.

## Unreleased (branch `fix/sentia-band-and-model`)
- Routing now follows the portfolio three-band standard: HIGH >= 0.80 pass-through, AMBIGUOUS 0.55–0.79 to Claude, LOW < 0.55 to Claude and flagged. Previously only 0.55–0.75 was routed, so 0.76–0.79 was missed and LOW was unhandled.
- New `band()` helper, `CONFIDENCE_HIGH = 0.80` constant (replaces `EDGE_CASE_HIGH = 0.75`), `InferenceResult.band` field, band passed in the Synthesizer prompt, dashboard updated.
- Model name reconciled on `claude-sonnet-5` (code is source of truth); `CLAUDE.md` corrected from `claude-sonnet-4-6`.
- Tests updated and extended (16 pass locally).

## Unreleased (branch `docs/sentia-sleep-comment`)
- Comment only: `src/claude_synthesizer.py` backoff line now reads "waits 5s then 10s between the 3 attempts; no sleep after the last" (the old `5s → 10s → 20s` comment was wrong; no behaviour change).

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `overview_architecture.md`, `MODEL_CARD.md`, this changelog. Flags two TODOs: band thresholds vs portfolio standard, and Claude model name mismatch.

## 2026-07-01
- Initial: distilBERT sentiment + Claude Synthesizer.
