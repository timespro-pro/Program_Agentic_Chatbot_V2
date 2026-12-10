"""Shared Paid / Non Paid source classification and filtering."""
from __future__ import annotations
import pandas as pd

PAID_SOURCES = {"google", "facebook", "linkedin", "affiliate", "affiliates"}
SOURCE_FILTER_OPTIONS = ["All", "Paid", "Non Paid"]


def classify_source(value) -> str:
    """Classify source_created; all sources outside the paid allow-list are Non Paid."""
    normalized = "" if pd.isna(value) else str(value).strip().casefold()
    return "Paid" if normalized in PAID_SOURCES else "Non Paid"


def apply_source_filter(df: pd.DataFrame, selection: str = "All") -> pd.DataFrame:
    """Return a filtered copy. Missing/unknown sources fall into Non Paid."""
    if df is None:
        return pd.DataFrame()
    result = df.copy()
    choice = str(selection or "All").strip().casefold()
    if choice == "all" or "source_created" not in result.columns:
        return result
    desired = "Paid" if choice == "paid" else "Non Paid"
    source_class = result["source_created"].map(classify_source)
    return result.loc[source_class.eq(desired)].copy()
