# Chart palette + confidence bands. Single source of truth; see CLAUDE.md.
# Portfolio three-band standard: HIGH >= 0.80 | AMBIGUOUS 0.55-0.79 | LOW < 0.55
CONFIDENCE_HIGH = 0.80
EDGE_CASE_LOW = 0.55  # lower bound of AMBIGUOUS; below this is LOW

POSITIVE_COLOR = "#22c55e"  # green-500
NEGATIVE_COLOR = "#ef4444"  # red-500
NEUTRAL_COLOR = "#94a3b8"   # slate-400
EDGE_COLOR = "#f59e0b"      # amber-500
