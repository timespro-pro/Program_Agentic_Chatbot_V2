"""Shared Paid / Non-Paid source classification and filtering.

The current project datasets use ``source_created``; newer/alternate datasets
may expose the same dimension as ``source``. Both are supported centrally.
"""
from __future__ import annotations

import pandas as pd

PAID_SOURCES = {"google", "facebook", "linkedin", "affiliate"}
SOURCE_FILTER_OPTIONS = ["All", "Paid", "Non-Paid"]
SOURCE_COLUMN_CANDIDATES = ("source", "source_created")


def get_source_column(df: pd.DataFrame) -> str | None:
    """Return the preferred source column available in a dataframe."""
    if df is None:
        return None
    return next((column for column in SOURCE_COLUMN_CANDIDATES if column in df.columns), None)


def normalize_source_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize source aliases and add one reusable Paid/Non-Paid label.

    ``source_type`` is derived from the source value and is safe to use across
    all analysis modules. Existing source labels are preserved unchanged.
    """
    result = df.copy()
    if "source" not in result.columns and "source_created" in result.columns:
        result["source"] = result["source_created"]
    elif "source_created" not in result.columns and "source" in result.columns:
        # Existing analysis modules still group on source_created.
        result["source_created"] = result["source"]

    source_column = get_source_column(result)
    if source_column is not None:
        result["source_type"] = result[source_column].map(classify_source)
    return result


def classify_source(value) -> str:
    """Classify the four explicitly paid source names; everything else is Non-Paid."""
    normalized = "" if pd.isna(value) else str(value).strip().casefold()
    return "Paid" if normalized in PAID_SOURCES else "Non-Paid"


def apply_source_filter(df: pd.DataFrame, selection: str = "All") -> pd.DataFrame:
    """Return a filtered copy; unknown, blank and null source values are Non-Paid."""
    if df is None:
        return pd.DataFrame()

    result = normalize_source_columns(df)
    choice = str(selection or "All").strip().casefold().replace(" ", "-")
    if choice == "all":
        return result

    if "source_type" not in result.columns:
        # Datasets without a source dimension (e.g. reference tables) are unchanged.
        return result

    desired = "Paid" if choice == "paid" else "Non-Paid"
    return result.loc[result["source_type"].eq(desired)].copy()
