"""Internal numerical-cache namespace; deliberately imports no core modules."""

EXTRACTION_VERSION = "context-v2"

NUMERICAL_CACHE_TYPES = frozenset({
    "financials", "ttm_metrics", "quarter_metrics", "sec_income_history_v2",
    "sec_income_history", "income_history", "balance_history", "cashflow_history",
    "product_segments", "geo_segments", "cross_check",
})
