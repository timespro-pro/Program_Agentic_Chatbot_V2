"""
Overall-business, peer-aware Optimal Launch Metrics engine.

The model uses the Category Analysis dataset (one consolidated row per program_code)
as its business-wide training and benchmarking source. It creates gradual, bounded
three-year targets for the next launch of the selected program.

Forecasts are planning estimates, not guarantees. Missing data is not treated as zero.
"""
from __future__ import annotations

import re
import os
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from source_filter import apply_source_filter
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OVERALL_DATA_PATH = BASE_DIR / "data" / "Category Analysis Data.csv"

ADDITIVE_COLUMNS = [
    "leads", "warm_leads", "applications", "enrollments", "gsv_cr", "spends",
    "Planned_Budget", "Planned_Lead", "Planned_Application",
    "Planned_Enrollment", "Planned_GSV",
    "previous_batch_leads", "previous_batch_warm_leads",
    "previous_batch_applications", "previous_batch_enrollments",
    "previous_batch_gsv_cr", "previous_batch_spends",
]
SNAPSHOT_COLUMNS = [
    "paid_leads", "paid_enrollments", "paid_gsv_cr", "paid_spends",
    "planned_paid_leads", "planned_paid_enrollments",
    "planned_paid_gsv", "planned_paid_spends",
]
ATTRIBUTE_COLUMNS = [
    "program_name", "tech_management", "category", "financial_year",
    "New_Repeat", "program_fee_bucket", "program_fee",
    "total_program_fees_no_gst", "sale_duration_in_days_new",
    "institute_name_new", "program_type", "program_class",
]

METRIC_LABELS = {
    "leads": "Leads",
    "warm_leads": "Warm leads",
    "applications": "Applications",
    "enrollments": "Enrollments",
    "L2W": "Lead → warm lead",
    "L2A": "Lead → application",
    "A2E": "Application → enrollment",
    "L2E": "Lead → enrollment",
    "gsv_cr": "GSV",
    "spends": "Spend",
    "CPL": "CPL",
    "CAC": "CAC",
}



# Market intelligence is maintained as a local JSON cache, separate from model-training data.
MARKET_INTELLIGENCE_PATH = BASE_DIR / "data" / "market_intelligence.json"
MARKET_INTELLIGENCE_BACKUP_DIR = BASE_DIR / "data" / "market_intelligence_backups"
INDIA_ADVERTISING_GROWTH_2026 = 0.088
INDIA_ADVERTISING_SOURCE = "https://www.wppmedia.com/news/this-year-next-year-india-midyear-2026"


def load_market_intelligence() -> dict[str, Any]:
    """Read the local market-intelligence cache. No network call occurs during normal app use."""
    try:
        with MARKET_INTELLIGENCE_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _market_api_key() -> str:
    """Resolve the OpenAI key from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st
        key = st.secrets.get("OPENAI_API_KEY", "")
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY", "")


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating a surrounding Markdown fence."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    first, last = raw.find("{"), raw.rfind("}")
    if first < 0 or last <= first:
        raise ValueError("AI response did not contain a JSON object.")
    payload = json.loads(raw[first:last + 1])
    if not isinstance(payload, dict):
        raise ValueError("AI response must be a JSON object.")
    return payload


def _validate_market_profile(profile: dict[str, Any], label: str) -> None:
    """Reject incomplete or implausible profiles before they can replace the cache."""
    required_text = ("market_name", "growth_metric", "source_name", "source_url", "source_date")
    for field in required_text:
        if not str(profile.get(field, "")).strip():
            raise ValueError(f"{label}: missing required field '{field}'.")
    url = str(profile["source_url"]).strip()
    if not url.startswith("https://"):
        raise ValueError(f"{label}: source_url must be an HTTPS URL.")
    try:
        growth = float(profile["growth_pct"])
        relevance = float(profile["relevance"])
        confidence = float(profile["confidence"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{label}: growth_pct, relevance and confidence must be numeric.")
    if not -20 <= growth <= 100:
        raise ValueError(f"{label}: growth_pct {growth} is outside the accepted -20 to 100 range.")
    if not 0 <= relevance <= 1 or not 0 <= confidence <= 1:
        raise ValueError(f"{label}: relevance and confidence must be between 0 and 1.")


def _atomic_write_market_cache(payload: dict[str, Any]) -> None:
    """Back up the previous cache and atomically replace it only after validation."""
    MARKET_INTELLIGENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MARKET_INTELLIGENCE_PATH.exists():
        MARKET_INTELLIGENCE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = MARKET_INTELLIGENCE_BACKUP_DIR / f"market_intelligence_{stamp}.json"
        backup_path.write_bytes(MARKET_INTELLIGENCE_PATH.read_bytes())

    fd, temp_name = tempfile.mkstemp(
        prefix="market_intelligence_", suffix=".json",
        dir=str(MARKET_INTELLIGENCE_PATH.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, MARKET_INTELLIGENCE_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def refresh_market_intelligence_with_ai(
    categories: list[str] | None = None,
    verticals: list[str] | None = None,
) -> dict[str, Any]:
    """
    Research current India market indicators using OpenAI web search, validate the
    returned profiles, and atomically replace the local JSON cache.

    The existing cache is left untouched if the API call or validation fails.
    """
    api_key = _market_api_key()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured. Add it to Streamlit Secrets or the deployment environment."
        )

    existing = load_market_intelligence()
    category_names = sorted(set(categories or existing.get("category_profiles", {}).keys()))
    vertical_names = sorted(set(verticals or existing.get("vertical_fallbacks", {}).keys()))
    if not category_names:
        raise RuntimeError("No program categories were found to research.")

    try:
        import streamlit as st
        model = st.secrets.get("OPENAI_MODEL", "gpt-5.6")
    except Exception:
        model = os.getenv("OPENAI_MODEL", "gpt-5.6")

    prompt = f"""
Research current, credible India-specific market intelligence for executive education,
professional education and the following TimesPro program taxonomy.

CATEGORIES: {json.dumps(category_names, ensure_ascii=False)}
VERTICALS: {json.dumps(vertical_names, ensure_ascii=False)}

Return ONE complete JSON object only, with this schema:
{{
  "schema_version": 1,
  "last_updated": "YYYY-MM-DD",
  "country": "India",
  "india_advertising_growth_pct": number,
  "india_advertising_source": "https://...",
  "default_profile": PROFILE,
  "vertical_fallbacks": {{"vertical name": PROFILE}},
  "category_profiles": {{"exact category name": PROFILE}}
}}

Each PROFILE must contain:
market_name, growth_pct (numeric percentage, not decimal),
growth_metric (state whether CAGR, annual growth, spending growth, hiring growth, etc.),
source_name, source_url (direct HTTPS source), source_date (publication date),
relevance (0 to 1), confidence (0 to 1), relevance_label, confidence_label,
scope_note, match_label, and forecast_period where available.

RESEARCH RULES:
- Use web search. Prefer official Indian government sources, regulators, industry bodies,
  credible associations and established research providers.
- Research each category according to its actual education / professional learning
  demand context. Do not assign one generic rate to every category.
- Distinguish direct education-market growth from adjacent industry indicators.
  For example, IT spending growth is NOT AI course enrolment growth.
- Do not invent numbers, dates, sources or URLs. If no credible category-specific
  metric is found, retain a conservative broad India higher-education fallback and
  clearly label the category data gap with low relevance.
- Do not treat a market size as a growth rate.
- Prefer the newest source that clearly states the metric and forecast period.
- Include the direct source URL and publication date for every profile.
- Keep category keys exactly as supplied. Return all requested category keys and
  all requested vertical keys, even if some must use a clearly labelled fallback.
- Set relevance lower for adjacent-industry proxies and confidence lower when only
  one commercial research provider supports the estimate.
- `india_advertising_growth_pct` is contextual only; it must not be confused with
  education-market growth.
- Do not add markdown, explanations, citations outside JSON, or code fences.
"""

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, timeout=180.0, max_retries=1)
        response = client.responses.create(
            model=model,
            tools=[{"type": "web_search_preview"}],
            instructions=(
                "You are an India market-intelligence research analyst. Research current sources "
                "using web search. Return valid JSON only. Never fabricate market figures or sources. "
                "Clearly label adjacent-industry proxies and data gaps."
            ),
            input=prompt,
            max_output_tokens=14000,
        )
        generated = _extract_json_object(response.output_text or "")
    except Exception as exc:
        raise RuntimeError(f"AI market research failed: {exc}") from exc

    # Preserve existing data if the model omits a profile; only replace with validated entries.
    updated = dict(existing)
    updated.update({
        "schema_version": 1,
        "last_updated": datetime.now().strftime("%Y-%m-%d"),
        "country": "India",
    })

    candidate_default = generated.get("default_profile")
    if not isinstance(candidate_default, dict):
        raise ValueError("Refresh was not applied: AI did not return a default India market profile.")
    _validate_market_profile(candidate_default, "default_profile")
    updated["default_profile"] = candidate_default

    for collection in ("vertical_fallbacks", "category_profiles"):
        generated_collection = generated.get(collection, {})
        if not isinstance(generated_collection, dict):
            raise ValueError(f"AI response has an invalid '{collection}' object.")
        old_collection = dict(existing.get(collection, {}))
        validated_count = 0
        for key, candidate in generated_collection.items():
            if key not in (vertical_names if collection == "vertical_fallbacks" else category_names):
                continue
            if not isinstance(candidate, dict):
                continue
            _validate_market_profile(candidate, f"{collection}.{key}")
            old_collection[key] = candidate
            validated_count += 1

        # Require every requested taxonomy item to be present and validated before replacement.
        required_keys = vertical_names if collection == "vertical_fallbacks" else category_names
        missing = [key for key in required_keys if key not in old_collection]
        missing_updates = [key for key in required_keys if key not in generated_collection]
        if missing or missing_updates:
            affected = missing_updates or missing
            raise ValueError(
                f"Refresh was not applied: AI did not return complete profiles for "
                f"{', '.join(affected[:8])}."
            )
        if validated_count == 0 and required_keys:
            raise ValueError(f"AI returned no validated updates for '{collection}'.")
        updated[collection] = old_collection

    ad_growth = generated.get("india_advertising_growth_pct")
    ad_source = generated.get("india_advertising_source")
    if ad_growth is not None:
        ad_growth = float(ad_growth)
        if not -20 <= ad_growth <= 100:
            raise ValueError("India advertising growth value is outside the accepted range.")
        updated["india_advertising_growth_pct"] = ad_growth
    if isinstance(ad_source, str) and ad_source.startswith("https://"):
        updated["india_advertising_source"] = ad_source

    updated["refresh_metadata"] = {
        "refresh_method": "OpenAI Responses API with web search",
        "model": model,
        "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
        "category_profiles_refreshed": len(generated.get("category_profiles", {})),
        "vertical_profiles_refreshed": len(generated.get("vertical_fallbacks", {})),
        "requires_human_review": True,
    }

    _atomic_write_market_cache(updated)
    return {
        "last_updated": updated["last_updated"],
        "category_profiles_refreshed": updated["refresh_metadata"]["category_profiles_refreshed"],
        "vertical_profiles_refreshed": updated["refresh_metadata"]["vertical_profiles_refreshed"],
        "path": str(MARKET_INTELLIGENCE_PATH),
        "requires_human_review": True,
    }


def recommend_market_weight(growth_pct: float, relevance: float, confidence: float) -> int:
    """Dynamic 5–30% influence based on growth, program relevance and source confidence."""
    growth_score = float(np.clip(max(growth_pct, 0.0) / 30.0, 0.0, 1.0))
    relevance_score = float(np.clip(relevance, 0.0, 1.0))
    confidence_score = float(np.clip(confidence, 0.0, 1.0))
    score = 0.45 * growth_score + 0.35 * relevance_score + 0.20 * confidence_score
    raw_weight = 5.0 + 25.0 * score
    return int(np.clip(5 * round(raw_weight / 5), 5, 30))


def get_market_profile(vertical: str, category: str) -> dict[str, Any]:
    """Resolve category-specific market data, then vertical/global fallback."""
    data = load_market_intelligence()
    profiles = data.get("category_profiles", {})
    key = str(category or "").strip()
    profile = profiles.get(key)
    matched_level = "category" if profile else "fallback"
    if not profile:
        profile = data.get("vertical_fallbacks", {}).get(str(vertical or "").strip())
    if not profile:
        profile = data.get("default_profile", {})
    profile = dict(profile or {})
    growth_pct = float(profile.get("growth_pct", 8.1))
    relevance = float(profile.get("relevance", 0.30))
    confidence = float(profile.get("confidence", 0.50))
    profile["recommended_weight"] = recommend_market_weight(growth_pct, relevance, confidence)
    if "broad education fallback" in str(profile.get("match_label", "")).lower():
        profile["recommended_weight"] = min(profile["recommended_weight"], 10)
    profile["matched_level"] = matched_level
    profile["match_label"] = profile.get(
        "match_label", "Category-mapped market indicator" if matched_level == "category" else "Fallback proxy"
    )
    profile["market_growth_rate"] = growth_pct / 100.0
    profile["advertising_growth_pct"] = float(data.get("india_advertising_growth_pct", 8.8))
    profile["advertising_source_url"] = data.get("india_advertising_source", INDIA_ADVERTISING_SOURCE)
    profile["data_last_updated"] = data.get("last_updated", "Not recorded")
    return profile

def infer_next_batch_code(selected_code: str) -> str:
    code = str(selected_code or "").strip()
    match = re.match(r"^(.*?)(\d+)$", code)
    if not match:
        return ""
    prefix, digits = match.groups()
    return f"{prefix}{int(digits) + 1:0{len(digits)}d}"


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False).str.replace("%", "", regex=False),
        errors="coerce",
    )


def load_overall_business_data() -> pd.DataFrame:
    """Load the same full business dataset used by Category Analysis."""
    if not OVERALL_DATA_PATH.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(OVERALL_DATA_PATH, low_memory=False)
    except Exception:
        return pd.DataFrame()


def consolidate_overall_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Consolidate source rows into one record per program_code without double counting snapshots."""
    if raw_df is None or raw_df.empty or "program_code" not in raw_df.columns:
        return pd.DataFrame()
    d = raw_df.copy()
    d.columns = [str(c).strip() for c in d.columns]
    d["program_code"] = d["program_code"].astype("string").str.strip()
    d = d[d["program_code"].notna() & d["program_code"].ne("")].copy()

    for col in ADDITIVE_COLUMNS + SNAPSHOT_COLUMNS + [
        "program_fee", "total_program_fees_no_gst", "sale_duration_in_days_new"
    ]:
        if col in d.columns:
            d[col] = _numeric(d[col])

    agg: dict[str, Any] = {}
    for col in ATTRIBUTE_COLUMNS:
        if col in d.columns:
            agg[col] = lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan
    for col in ADDITIVE_COLUMNS:
        if col in d.columns:
            agg[col] = lambda s: s.sum(min_count=1)
    for col in SNAPSHOT_COLUMNS:
        if col in d.columns:
            agg[col] = lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan

    p = d.groupby("program_code", as_index=False, dropna=False).agg(agg)
    for col in ["program_fee", "total_program_fees_no_gst", "sale_duration_in_days_new"]:
        if col not in p.columns or p[col].notna().sum() == 0:
            fallback = "total_program_fees_no_gst" if col == "program_fee" else None
            if fallback and fallback in p.columns:
                p[col] = p[fallback]
    if "program_name" not in p.columns:
        p["program_name"] = p["program_code"]
    p["program_name"] = p["program_name"].fillna(p["program_code"]).astype(str).str.strip()
    for col in ["tech_management", "category", "financial_year", "New_Repeat", "program_fee_bucket"]:
        if col not in p.columns:
            p[col] = "Unknown"
        p[col] = p[col].fillna("Unknown").astype(str).str.strip()

    p["L2W"] = np.where(p.get("leads", 0) > 0, p.get("warm_leads", np.nan) / p.get("leads", np.nan), np.nan)
    p["L2A"] = np.where(p.get("leads", 0) > 0, p.get("applications", np.nan) / p.get("leads", np.nan), np.nan)
    p["A2E"] = np.where(p.get("applications", 0) > 0, p.get("enrollments", np.nan) / p.get("applications", np.nan), np.nan)
    p["L2E"] = np.where(p.get("leads", 0) > 0, p.get("enrollments", np.nan) / p.get("leads", np.nan), np.nan)
    p["CPL"] = np.where(p.get("leads", 0) > 0, p.get("spends", np.nan) / p.get("leads", np.nan), np.nan)
    p["CAC"] = np.where(p.get("enrollments", 0) > 0, p.get("spends", np.nan) / p.get("enrollments", np.nan), np.nan)
    p["GSV_per_enrollment"] = np.where(p.get("enrollments", 0) > 0, p.get("gsv_cr", np.nan) / p.get("enrollments", np.nan), np.nan)
    p["_program_family"] = p["program_name"].str.replace(r"[_\-\s]*\d+$", "", regex=True).str.strip().str.lower()
    p["_program_family"] = p["_program_family"].replace("", np.nan).fillna(p["program_code"].str.replace(r"\d+$", "", regex=True).str.lower())
    return p


def _percentile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    ranks = values.rank(pct=True)
    return ranks if higher_is_better else 1 - ranks


def _score_cohorts(data: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    d = data.copy()
    components = {
        "enrollment": ("enrollments", True),
        "conversion": ("L2E", True),
        "revenue": ("gsv_cr", True),
        "volume": ("leads", True),
        "cost": ("CAC", False),
    }
    weighted = pd.Series(0.0, index=d.index)
    used = pd.Series(0.0, index=d.index)
    for key, (column, higher) in components.items():
        if column not in d.columns:
            continue
        score = _percentile_score(d[column], higher)
        valid = score.notna()
        weighted.loc[valid] += score.loc[valid] * float(weights.get(key, 0))
        used.loc[valid] += float(weights.get(key, 0))
    d["performance_score"] = np.where(used > 0, weighted / used, np.nan)
    valid_scores = d["performance_score"].dropna()
    if len(valid_scores) < 8:
        d["performance_cohort"] = "Insufficient benchmark sample"
    else:
        q40, q70 = valid_scores.quantile([0.40, 0.70])
        d["performance_cohort"] = np.select(
            [d.performance_score >= q70, d.performance_score >= q40],
            ["Best / good", "Medium"],
            default="Below medium",
        )
    return d


def _family_history(data: pd.DataFrame, selected_code: str) -> pd.DataFrame:
    row = data[data.program_code.astype(str).eq(str(selected_code))]
    if row.empty:
        return row
    family = row.iloc[0]["_program_family"]
    family_rows = data[data["_program_family"].eq(family)].copy()
    return family_rows


def _latest_program_record(history: pd.DataFrame) -> pd.Series | None:
    if history.empty:
        return None
    fy = history["financial_year"].astype(str).str.extract(r"(\d+)")[0]
    order = pd.to_numeric(fy, errors="coerce")
    return history.assign(_fy_order=order).sort_values("_fy_order").iloc[-1]


def _fit_peer_models(training: pd.DataFrame, current: pd.Series) -> tuple[dict[str, float], str]:
    """Fit overall-business models on medium-to-best observations; use robust peers if unavailable."""
    model_values: dict[str, float] = {}
    method = "Weighted peer benchmarks"
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
    except Exception:
        return model_values, method + " (ML package unavailable; benchmark fallback)"

    categorical = [c for c in ["tech_management", "category", "New_Repeat", "program_fee_bucket"] if c in training]
    numeric = [c for c in ["program_fee", "leads", "sale_duration_in_days_new"] if c in training]
    features = categorical + numeric
    if len(training) < 35 or not features:
        return model_values, method + " (limited training sample; benchmark fallback)"

    transformers = []
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ]), numeric))
    preprocess = ColumnTransformer(transformers)
    x_current = pd.DataFrame([{c: current.get(c, np.nan) for c in features}])
    for target in ["L2W", "L2A", "A2E", "GSV_per_enrollment", "CPL"]:
        if target not in training:
            continue
        y = pd.to_numeric(training[target], errors="coerce")
        valid = y.notna() & np.isfinite(y)
        if target in {"L2W", "L2A"} and "leads" in training:
            valid &= pd.to_numeric(training["leads"], errors="coerce").ge(500)
        elif target == "A2E" and "applications" in training:
            valid &= pd.to_numeric(training["applications"], errors="coerce").ge(20)
        elif target == "GSV_per_enrollment" and "enrollments" in training:
            valid &= pd.to_numeric(training["enrollments"], errors="coerce").ge(10)
        elif target == "CPL" and "leads" in training:
            valid &= pd.to_numeric(training["leads"], errors="coerce").ge(500)
        if valid.sum() < 35:
            continue
        model = Pipeline([
            ("prep", preprocess),
            ("rf", RandomForestRegressor(
                n_estimators=220, min_samples_leaf=5, max_features=0.85,
                random_state=42, n_jobs=-1,
            )),
        ])
        try:
            model.fit(training.loc[valid, features], y.loc[valid])
            prediction = float(model.predict(x_current)[0])
            if np.isfinite(prediction):
                if target in {"L2W", "L2A", "A2E"}:
                    prediction = float(np.clip(prediction, 0.001, 0.95))
                elif target == "CPL":
                    prediction = max(0.0, prediction)
                else:
                    prediction = max(0.0, prediction)
                model_values[target] = prediction
        except Exception:
            continue
    if model_values:
        method = "Overall-business Random Forest + vertical/category peer benchmarks"
    return model_values, method


def _weighted_benchmark(
    peers: pd.DataFrame, category_peers: pd.DataFrame, vertical_peers: pd.DataFrame,
    target: str, weights: dict[str, float]
) -> float:
    """Blend category, vertical and overall benchmark levels with evidence-aware fallback."""
    sources = [
        (category_peers, 0.55, 8),
        (vertical_peers, 0.30, 12),
        (peers, 0.15, 20),
    ]
    vals = []
    for frame, weight, minimum in sources:
        if target not in frame.columns:
            continue
        reliable = frame.copy()
        if target in {"L2W", "L2A", "L2E"} and "leads" in reliable:
            reliable = reliable[pd.to_numeric(reliable["leads"], errors="coerce").ge(500)]
        elif target == "A2E" and "applications" in reliable:
            reliable = reliable[pd.to_numeric(reliable["applications"], errors="coerce").ge(20)]
        elif target == "GSV_per_enrollment" and "enrollments" in reliable:
            reliable = reliable[pd.to_numeric(reliable["enrollments"], errors="coerce").ge(10)]
        elif target == "CPL" and "leads" in reliable:
            reliable = reliable[pd.to_numeric(reliable["leads"], errors="coerce").ge(500)]
        s = pd.to_numeric(reliable[target], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) >= minimum:
            vals.append((float(s.quantile(0.65)), weight))
    if not vals:
        s = pd.to_numeric(peers.get(target, pd.Series(dtype=float)), errors="coerce").dropna()
        return float(s.median()) if len(s) else float("nan")
    # Higher user priority moves the target from the median toward a stronger peer percentile.
    dimension = (
        "conversion" if target in {"L2W", "L2A", "A2E"}
        else "revenue" if target == "GSV_per_enrollment"
        else "cost" if target == "CPL"
        else "enrollment"
    )
    priority = float(weights.get(dimension, 0))
    max_priority = max([float(v) for v in weights.values()] + [1.0])
    quantile = 0.50 + 0.25 * (priority / max_priority)
    if target == "CPL":
        quantile = 1.0 - quantile  # lower CPL is better
    weighted_vals = []
    for frame, weight, minimum in sources:
        if target not in frame.columns:
            continue
        reliable = frame.copy()
        if target in {"L2W", "L2A", "L2E"} and "leads" in reliable:
            reliable = reliable[pd.to_numeric(reliable["leads"], errors="coerce").ge(500)]
        elif target == "A2E" and "applications" in reliable:
            reliable = reliable[pd.to_numeric(reliable["applications"], errors="coerce").ge(20)]
        elif target == "GSV_per_enrollment" and "enrollments" in reliable:
            reliable = reliable[pd.to_numeric(reliable["enrollments"], errors="coerce").ge(10)]
        elif target == "CPL" and "leads" in reliable:
            reliable = reliable[pd.to_numeric(reliable["leads"], errors="coerce").ge(500)]
        s = pd.to_numeric(reliable[target], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) >= minimum:
            weighted_vals.append((float(s.quantile(quantile)), weight))
    if not weighted_vals:
        s = pd.to_numeric(peers.get(target, pd.Series(dtype=float)), errors="coerce").dropna()
        return float(s.quantile(quantile)) if len(s) else float("nan")
    total = sum(w for _, w in weighted_vals)
    return sum(v * w for v, w in weighted_vals) / total


def build_optimal_launch_recommendation(
    overall_df: pd.DataFrame,
    selected_code: str,
    weights: dict[str, float],
    vertical: str = "Auto",
    category: str = "Auto",
    market_intel_enabled: bool = False,
    market_weight: float = 15.0,
    market_growth_rate: float = 0.081,
    market_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    next_code = infer_next_batch_code(selected_code)
    data = consolidate_overall_data(overall_df)
    if data.empty:
        return {"error": "The overall business dataset could not be loaded or consolidated."}
    selected = data[data.program_code.astype(str).eq(str(selected_code))]
    if selected.empty:
        return {"error": f"Selected program code {selected_code} was not found in the overall business dataset."}

    selected_row = selected.iloc[0].copy()
    selected_vertical = str(selected_row.get("tech_management", "Unknown"))
    selected_category = str(selected_row.get("category", "Unknown"))
    selected_family = _family_history(data, selected_code)
    # Forecast from the exact selected batch, not the newest sibling batch.
    # A later batch may already exist in the overall dataset and must not leak into
    # the prediction for the selected batch's next launch.
    current = selected_row.copy()

    # Benchmark context is derived only from the selected program's own attributes.
    # UI vertical/category controls are discovery filters for the program-code list;
    # they must never alter training data or peer benchmark selection.
    use_vertical = selected_vertical
    use_category = selected_category
    vertical_peers = data[data.tech_management.astype(str).eq(use_vertical)].copy()
    category_peers = vertical_peers[vertical_peers.category.astype(str).eq(use_category)].copy()
    category_fallback = False
    vertical_fallback = False
    if len(category_peers) < 8:
        category_peers = data[data.category.astype(str).eq(use_category)].copy()
        category_fallback = True
    if len(vertical_peers) < 12:
        vertical_peers = data.copy()
        vertical_fallback = True

    scored = _score_cohorts(data, weights)
    # Exclude tiny-denominator batches from benchmark model fitting to avoid inflated rates.
    reliable_scored = scored[
        pd.to_numeric(scored.get("leads", pd.Series(index=scored.index, dtype=float)), errors="coerce").ge(500)
    ].copy()
    training = reliable_scored[
        reliable_scored.performance_cohort.isin(["Best / good", "Medium"])
    ].copy()
    if len(training) < 35:
        training = reliable_scored[reliable_scored.performance_score.notna()].copy()

    ml_values, method = _fit_peer_models(training, current)
    targets = {}
    for target in ["L2W", "L2A", "A2E", "GSV_per_enrollment", "CPL"]:
        peer_value = _weighted_benchmark(data, category_peers, vertical_peers, target, weights)
        model_value = ml_values.get(target, np.nan)
        if np.isfinite(model_value) and np.isfinite(peer_value):
            # Model has 60% influence; peer benchmark stabilizes small or noisy cohorts.
            target_value = 0.60 * model_value + 0.40 * peer_value
        elif np.isfinite(model_value):
            target_value = model_value
        else:
            target_value = peer_value
        targets[target] = target_value

    # Cost targets should not become worse than the selected program's observed cost.
    current_cpl = pd.to_numeric(pd.Series([selected_row.get("CPL", np.nan)]), errors="coerce").iloc[0]
    if np.isfinite(current_cpl) and np.isfinite(targets.get("CPL", np.nan)):
        targets["CPL"] = min(float(current_cpl), float(targets["CPL"]))

    # Bound targets to avoid extreme forecasts: never leap beyond category/vertical P75.
    for target in ["L2W", "L2A", "A2E"]:
        if np.isfinite(targets[target]):
            caps = []
            for frame in [category_peers, vertical_peers]:
                vals = pd.to_numeric(frame.get(target, pd.Series(dtype=float)), errors="coerce").dropna()
                if len(vals) >= 8:
                    caps.append(float(vals.quantile(0.75)))
            if caps:
                targets[target] = min(targets[target], max(caps))
            targets[target] = max(0.0, targets[target])

    # Current funnel baseline: derive from consolidated latest program batch.
    baseline = {}
    for c in ["leads", "warm_leads", "applications", "enrollments", "gsv_cr", "spends",
              "L2W", "L2A", "A2E", "L2E", "CPL", "CAC", "GSV_per_enrollment"]:
        baseline[c] = float(current[c]) if c in current.index and pd.notna(current[c]) else np.nan

    # Lead growth is based on the selected program's own historical year-over-year lead trend.
    fam = selected_family.copy()
    # Use only the selected batch and its preceding siblings; exclude later batch codes.
    selected_suffix = re.search(r"(\d+)$", str(selected_code))
    if selected_suffix:
        selected_number = int(selected_suffix.group(1))
        fam["_batch_number"] = pd.to_numeric(
            fam.program_code.astype(str).str.extract(r"(\d+)$")[0], errors="coerce"
        )
        fam = fam[fam["_batch_number"].isna() | (fam["_batch_number"] <= selected_number)]
    else:
        fam = fam[fam.program_code.astype(str).eq(str(selected_code))]
    fam["__fy"] = pd.to_numeric(fam.financial_year.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    fam = fam.dropna(subset=["__fy"])
    # Aggregate same-family sibling batches within each FY before calculating growth.
    fam = fam.groupby("__fy", as_index=False).agg(leads=("leads", lambda s: s.sum(min_count=1))).sort_values("__fy")
    growths = []
    if len(fam) >= 2:
        for i in range(1, len(fam)):
            prev, now = fam.iloc[i-1], fam.iloc[i]
            if pd.notna(prev.get("leads")) and prev.get("leads", 0) > 0 and pd.notna(now.get("leads")):
                growths.append(float(now.leads / prev.leads - 1))
    historical_lead_growth = float(np.clip(np.median(growths), -0.10, 0.20)) if growths else 0.0
    # Volume weight can move the historical growth assumption, bounded to avoid implausible leaps.
    historical_lead_growth = float(np.clip(
        historical_lead_growth * (
            0.75 + 0.5 * weights.get("volume", 0.20) / max(sum(weights.values()), 1e-9) * 5
        ), -0.10, 0.25
    ))

    # Optional external market intelligence: blend the program's historical lead trend
    # with India's higher-education market CAGR. This affects only the selected program's
    # lead-growth trajectory; it does not alter overall model training or peer filtering.
    applied_market_weight = (
        float(np.clip(market_weight, 0.0, 30.0)) / 100.0
        if market_intel_enabled else 0.0
    )
    market_growth_rate = float(market_growth_rate)
    lead_growth = (
        historical_lead_growth * (1.0 - applied_market_weight)
        + market_growth_rate * applied_market_weight
    )

    # Gradual target convergence: close 30%, 55%, then 75% of the gap to the target.
    convergence = [0.30, 0.55, 0.75]
    forecast_rows = []
    prior = dict(baseline)
    current_leads = baseline.get("leads", np.nan)
    for year, fraction in enumerate(convergence, start=1):
        leads = current_leads * ((1 + lead_growth) ** year) if np.isfinite(current_leads) else np.nan
        row = {"Year": f"Year {year}", "Leads": leads}
        for target, actual_col, output_col in [
            ("L2W", "L2W", "Lead → warm lead"),
            ("L2A", "L2A", "Lead → application"),
            ("A2E", "A2E", "Application → enrollment"),
        ]:
            start_value = baseline.get(actual_col, np.nan)
            end_value = targets.get(target, np.nan)
            if not np.isfinite(start_value):
                start_value = end_value
            value = start_value + (end_value - start_value) * fraction if np.isfinite(end_value) and np.isfinite(start_value) else np.nan
            row[output_col] = value
        warm = leads * row["Lead → warm lead"] if np.isfinite(leads) and np.isfinite(row["Lead → warm lead"]) else np.nan
        apps = leads * row["Lead → application"] if np.isfinite(leads) and np.isfinite(row["Lead → application"]) else np.nan
        enrollments = apps * row["Application → enrollment"] if np.isfinite(apps) and np.isfinite(row["Application → enrollment"]) else np.nan
        row["Warm leads"] = warm
        row["Applications"] = apps
        row["Enrollments"] = enrollments
        gpe_start = baseline.get("GSV_per_enrollment", np.nan)
        gpe_target = targets.get("GSV_per_enrollment", np.nan)
        gpe = gpe_start + (gpe_target - gpe_start) * fraction if np.isfinite(gpe_start) and np.isfinite(gpe_target) else (gpe_target if np.isfinite(gpe_target) else np.nan)
        row["GSV"] = enrollments * gpe if np.isfinite(enrollments) and np.isfinite(gpe) else np.nan
        cpl_start = baseline.get("CPL", np.nan)
        cpl_target = targets.get("CPL", np.nan)
        cpl = cpl_start + (cpl_target - cpl_start) * fraction if np.isfinite(cpl_start) and np.isfinite(cpl_target) else (cpl_target if np.isfinite(cpl_target) else np.nan)
        row["Spend"] = leads * cpl if np.isfinite(leads) and np.isfinite(cpl) else np.nan
        row["CPL"] = cpl
        row["CAC"] = row["Spend"] / enrollments if np.isfinite(row["Spend"]) and np.isfinite(enrollments) and enrollments > 0 else np.nan
        row["L2E"] = enrollments / leads if np.isfinite(enrollments) and np.isfinite(leads) and leads > 0 else np.nan
        row["YoY lead growth"] = lead_growth
        row["YoY enrollment growth"] = (
            row["Enrollments"] / prior.get("enrollments", np.nan) - 1
            if np.isfinite(row["Enrollments"]) and np.isfinite(prior.get("enrollments", np.nan)) and prior["enrollments"] > 0
            else np.nan
        )
        row["YoY GSV growth"] = (
            row["GSV"] / prior.get("gsv_cr", np.nan) - 1
            if np.isfinite(row["GSV"]) and np.isfinite(prior.get("gsv_cr", np.nan)) and prior["gsv_cr"] > 0
            else np.nan
        )
        forecast_rows.append(row)
        prior = {
            "enrollments": row["Enrollments"],
            "gsv_cr": row["GSV"],
        }

    # Peer references and performance diagnosis evidence.
    peer_reference = category_peers.copy()
    if "performance_score" not in peer_reference:
        peer_reference = _score_cohorts(peer_reference, weights)
    peer_reference = peer_reference.sort_values("performance_score", ascending=False, na_position="last").head(8)
    ref_cols = [c for c in [
        "program_code", "program_name", "tech_management", "category", "financial_year",
        "leads", "enrollments", "L2E", "gsv_cr", "CPL", "CAC", "performance_cohort"
    ] if c in peer_reference.columns]
    references = peer_reference[ref_cols].copy()

    diagnostics = []
    for label, base_key, target_key, higher in [
        ("Lead-to-warm conversion", "L2W", "L2W", True),
        ("Lead-to-application conversion", "L2A", "L2A", True),
        ("Application-to-enrollment conversion", "A2E", "A2E", True),
        ("Cost per lead", "CPL", "CPL", False),
    ]:
        actual = baseline.get(base_key, np.nan)
        target = targets.get(target_key, np.nan)
        if np.isfinite(actual) and np.isfinite(target):
            gap = target - actual
            if abs(gap) > max(abs(target) * 0.05, 0.0005):
                direction = "improve" if (gap > 0) == higher else "reduce"
                diagnostics.append({
                    "Area": label,
                    "Current": actual,
                    "Peer target": target,
                    "Recommended action": f"Gradually {direction} toward the peer benchmark; close 30% of the gap in Year 1.",
                })

    return {
        "next_code": next_code,
        "program_name": str(selected_row.get("program_name", selected_code)),
        "vertical": selected_vertical,
        "category": selected_category,
        "history_count": len(selected_family),
        "overall_program_count": len(data),
        "training_count": len(training),
        "vertical_peer_count": len(vertical_peers),
        "category_peer_count": len(category_peers),
        "category_fallback": category_fallback,
        "vertical_fallback": vertical_fallback,
        "benchmark_vertical": use_vertical,
        "benchmark_category": use_category,
        "method": method,
        "baseline": baseline,
        "targets": targets,
        "forecast": pd.DataFrame(forecast_rows),
        "references": references,
        "diagnostics": pd.DataFrame(diagnostics),
        "lead_growth": lead_growth,
        "historical_lead_growth": historical_lead_growth,
        "market_intel_enabled": bool(market_intel_enabled),
        "market_weight_applied": applied_market_weight * 100.0,
        "market_growth_rate": market_growth_rate,
        "market_profile": dict(market_profile or {}),
        "market_growth_source": (market_profile or {}).get("source_url", ""),
        "india_advertising_growth_2026": INDIA_ADVERTISING_GROWTH_2026,
        "india_advertising_source": INDIA_ADVERTISING_SOURCE,
    }


def _fmt_value(metric: str, value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if metric in {"L2W", "L2A", "A2E", "L2E", "YoY lead growth", "YoY enrollment growth", "YoY GSV growth"}:
        return f"{float(value):.1%}"
    if metric == "GSV":
        return f"{float(value):,.2f} Cr"
    if metric in {"Spend", "CPL", "CAC"}:
        return f"₹{float(value):,.0f}"
    return f"{float(value):,.0f}"


def render_optimal_launch_metrics(st, raw_df: pd.DataFrame, selected_code: str, source_filter: str = "All") -> None:
    """Render the overall-business, peer-aware three-year launch planning UI."""
    with st.container(border=True):
        st.markdown("### Optimal Launch Metrics")
        overall_df = load_overall_business_data()
        overall_df = apply_source_filter(overall_df, source_filter)
        if overall_df.empty:
            st.error("The overall Category Analysis dataset is missing. Expected: data/Category Analysis Data.csv")
            return
        overall_programs = consolidate_overall_data(overall_df)
        if overall_programs.empty or "program_code" not in overall_programs.columns:
            st.error("No valid program codes were found in the overall business dataset.")
            return

        # These are discovery filters only: they narrow the independent program-code
        # list. They do not change the overall-business training set or peer benchmarks.
        vertical_values = sorted(
            {
                str(v).strip()
                for v in overall_programs["tech_management"].dropna().tolist()
                if str(v).strip()
                and str(v).strip().casefold() not in {"category", "tech_management", "vertical"}
            },
            key=str.casefold,
        )
        vertical_options = ["All verticals"] + vertical_values
        selected_vertical_filter = st.selectbox(
            "Filter program codes by vertical",
            options=vertical_options,
            index=0,
            key="optimal_program_vertical_filter",
            help="Filters only the program/batch list below. It does not change model training or benchmarking.",
        )

        code_pool = overall_programs.copy()
        if selected_vertical_filter != "All verticals":
            code_pool = code_pool[
                code_pool.tech_management.astype(str).str.strip().eq(selected_vertical_filter)
            ]

        category_values = sorted(
            {str(v).strip() for v in code_pool["category"].dropna().tolist() if str(v).strip()},
            key=str.casefold,
        )
        category_options = ["All categories"] + category_values
        category_key = "optimal_program_category_filter"
        if st.session_state.get(category_key) not in category_options:
            st.session_state[category_key] = "All categories"
        selected_category_filter = st.selectbox(
            "Filter program codes by category",
            options=category_options,
            index=0,
            key=category_key,
            help="Further narrows the program/batch list. It does not change model training or benchmarking.",
        )
        if selected_category_filter != "All categories":
            code_pool = code_pool[
                code_pool.category.astype(str).str.strip().eq(selected_category_filter)
            ]

        program_codes = code_pool["program_code"].dropna().astype(str).str.strip()
        program_codes = sorted(
            {code for code in program_codes.tolist() if code},
            key=lambda value: [int(part) if part.isdigit() else part.lower()
                               for part in re.split(r"(\d+)", value)],
        )
        if not program_codes:
            st.warning("No program codes match the selected vertical/category filters. Broaden the filters to see more programs.")
            return

        # Keep the independent selection valid when a user changes either list filter.
        selector_key = "optimal_launch_program_code"
        if st.session_state.get(selector_key) not in program_codes:
            st.session_state[selector_key] = program_codes[-1]

        launch_selected_code = st.selectbox(
            "Program code / batch",
            options=program_codes,
            key=selector_key,
            help="Independent of Program Analysis. This selection controls only Optimal Launch Metrics.",
        )
        st.caption(
            "These vertical/category filters only help find a program code in the list. "
            "They do not filter the model-training data or change benchmark logic. "
            "The selected program's own vertical/category determine its peer context."
        )

        selected_rows = overall_programs[
            overall_programs.program_code.astype(str).eq(str(launch_selected_code))
        ]
        if selected_rows.empty:
            st.warning(
                f"{launch_selected_code} is not present in the overall business dataset. "
                "The launch forecast is paused rather than substituting an unrelated program."
            )
            return
        selected_row = selected_rows.iloc[0]

        next_code = infer_next_batch_code(launch_selected_code)
        if not next_code:
            st.warning("The selected program code does not end in a number, so the next batch code cannot be inferred.")
            return

        st.markdown(f"**Predicted next launch:** `{next_code}`")
        st.caption(
            "Overall business data is used for training and benchmarking. Targets improve gradually toward relevant peer performance; forecasts are planning scenarios, not guaranteed results."
        )

        with st.expander("Optimization weightage", expanded=False):
            st.caption("Adjust the importance of each dimension when ranking medium-to-best historical batches.")
            weight_cols = st.columns(5)
            labels = [
                ("enrollment", "Enrollment", 25),
                ("conversion", "Conversion", 25),
                ("revenue", "GSV / revenue", 20),
                ("cost", "Cost efficiency", 15),
                ("volume", "Lead volume", 15),
            ]
            weights = {}
            for i, (key, label, default) in enumerate(labels):
                with weight_cols[i]:
                    weights[key] = st.slider(
                        label, min_value=0, max_value=100, value=default, step=5,
                        key=f"optimal_weight_{key}",
                    )
            weight_total = sum(weights.values())
            st.caption(
                f"Weight total: {weight_total}%. Scores are normalized automatically. "
                "Set at least one weight above zero."
            )

        st.markdown("#### External Market Intelligence")
        cache_snapshot = load_market_intelligence()
        refresh_col, status_col = st.columns([1, 2])
        with refresh_col:
            if st.button(
                "↻ Reload India Market Intelligence",
                key="reload_india_market_intelligence",
                help="Uses AI web research to refresh category and vertical indicators, validates the result, then replaces the local JSON cache.",
                use_container_width=True,
            ):
                try:
                    with st.spinner(
                        "Researching current India market indicators, checking sources and validating category mappings..."
                    ):
                        refresh_result = refresh_market_intelligence_with_ai(
                            categories=sorted(
                                {
                                    str(value).strip()
                                    for value in overall_programs["category"].dropna().tolist()
                                    if str(value).strip()
                                }
                            ),
                            verticals=sorted(
                                {
                                    str(value).strip()
                                    for value in overall_programs["tech_management"].dropna().tolist()
                                    if str(value).strip()
                                }
                            ),
                        )
                    st.success(
                        "Market intelligence cache refreshed: "
                        f"{refresh_result['category_profiles_refreshed']} categories and "
                        f"{refresh_result['vertical_profiles_refreshed']} verticals."
                    )
                    st.warning(
                        "Review source URLs, publication dates and proxy definitions before relying on refreshed figures. "
                        "The previous cache has been backed up locally."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"Market intelligence refresh failed. The previous cached data was preserved. Details: {exc}"
                    )
        with status_col:
            st.caption(
                f"Cached dataset last updated: **{cache_snapshot.get('last_updated', 'Not recorded')}** · "
                "Normal runs read the local JSON cache and do not perform web research."
            )

        market_intel_enabled = st.checkbox(
            "Include India market growth in this program's launch forecast",
            value=False,
            key="optimal_market_intel_enabled",
            help="Uses market evidence mapped to the selected program category. It does not retrain the overall-business model.",
        )
        market_profile = get_market_profile(
            str(selected_row.get("tech_management", "Unknown")),
            str(selected_row.get("category", "Unknown")),
        )
        market_weight = float(market_profile.get("recommended_weight", 10))
        if market_intel_enabled:
            st.markdown(f"**Market profile: {market_profile.get('market_name', 'India relevant market')}**")
            st.caption(
                f"Mapped from selected program: {selected_row.get('tech_management', 'Unknown')} / "
                f"{selected_row.get('category', 'Unknown')} · {market_profile.get('match_label', 'Fallback proxy')}"
            )
            st.metric(
                "Relevant India market growth indicator",
                f"{market_profile.get('growth_pct', 8.1):.1f}%",
                help=str(market_profile.get("growth_metric", "Market growth proxy")),
            )
            mode = st.radio(
                "Market weightage mode",
                ["Automatic (recommended)", "Manual override"],
                horizontal=True,
                key="optimal_market_weight_mode",
            )
            if mode == "Manual override":
                market_weight = st.slider(
                    "External market intelligence weightage",
                    min_value=5, max_value=30,
                    value=int(market_profile.get("recommended_weight", 10)),
                    step=5,
                    key="optimal_market_intel_manual_weight",
                    help="Overrides the automatically recommended influence for this forecast only.",
                )
            else:
                st.caption(
                "Automatic weightage uses market growth (45%), program relevance (35%) and source confidence (20%); "
                "the resulting influence is rounded to 5-point steps and bounded between 5% and 30%."
            )
            st.caption(
                f"Applied external market weight: **{market_weight:.0f}%** · "
                f"Program relevance: **{market_profile.get('relevance_label', 'Moderate')}** · "
                f"Source confidence: **{market_profile.get('confidence_label', 'Medium')}**"
            )
            if market_profile.get("scope_note"):
                st.caption(f"Interpretation: {market_profile['scope_note']}")
            if market_profile.get("secondary_signal"):
                st.caption(f"Supporting signal: {market_profile['secondary_signal']}")
            st.caption(
                f"India advertising / marketing market growth: **{market_profile.get('advertising_growth_pct', 8.8):.1f}% in 2026** "
                "(context only; not substituted for the selected category's market indicator)."
            )
            source_name = market_profile.get("source_name", "Market research source")
            source_url = market_profile.get("source_url", "")
            if source_url:
                st.markdown(f"Source: [{source_name}]({source_url}) · Data reviewed: {market_profile.get('source_date', 'Not stated')}")
            st.caption(
                f"Market dataset last updated: {market_profile.get('data_last_updated', 'Not recorded')}. "
                "Market indicators are proxies for addressable demand, not guaranteed program enrolment growth."
            )

        if st.button("✦ Generate 3-Year Launch Plan", key="get_optimal_launch_metrics", type="primary", disabled=weight_total == 0):
            with st.spinner("Training on overall business data and building a gradual peer-aware launch plan..."):
                result = build_optimal_launch_recommendation(
                    overall_df,
                    launch_selected_code,
                    weights,
                    market_intel_enabled=market_intel_enabled,
                    market_weight=market_weight,
                    market_growth_rate=market_profile.get("market_growth_rate", 0.081),
                    market_profile=market_profile,
                )
            if result.get("error"):
                st.warning(result["error"])
                return

            # Publish the generated forecast and its evidence for the shared app-wide chatbot.
            st.session_state["optimal_launch_analysis_result"] = {
                "selected_program_code": launch_selected_code,
                "next_program_code": result.get("next_code"),
                "program_name": result.get("program_name"),
                "vertical": result.get("vertical"),
                "category": result.get("category"),
                "method": result.get("method"),
                "baseline": result.get("baseline", {}),
                "targets": result.get("targets", {}),
                "forecast": result.get("forecast", pd.DataFrame()).to_dict(orient="records"),
                "diagnostics": result.get("diagnostics", pd.DataFrame()).to_dict(orient="records"),
                "peer_references": result.get("references", pd.DataFrame()).to_dict(orient="records"),
                "market_intelligence_enabled": result.get("market_intel_enabled"),
                "market_weight_applied_pct": result.get("market_weight_applied"),
                "market_growth_rate": result.get("market_growth_rate"),
                "market_profile": result.get("market_profile", {}),
                "training_count": result.get("training_count"),
                "category_peer_count": result.get("category_peer_count"),
                "vertical_peer_count": result.get("vertical_peer_count"),
            }

            st.markdown(f"#### Recommended launch plan for `{result['next_code']}`")
            if result.get("market_intel_enabled"):
                st.info(
                    f"External market intelligence is ON: **{result['market_weight_applied']:.0f}%** "
                    f"weight applied to the lead-growth assumption. "
                    f"Historical lead-growth signal: {result['historical_lead_growth']:.1%}; "
                    f"{result.get('market_profile', {}).get('market_name', 'Selected market')} indicator: "
                    f"{result['market_growth_rate']:.1%}; "
                    f"market-adjusted lead-growth assumption: {result['lead_growth']:.1%}."
                )
            else:
                st.caption("External market intelligence is OFF. The forecast uses the existing internal-data methodology.")
            st.caption(
                f"Program: {result['program_name']} · {result['vertical']} / {result['category']} · "
                f"Overall batches: {result['overall_program_count']:,} · Training cohort: {result['training_count']:,} · "
                f"Selected-program history: {result['history_count']} · {result['method']}"
            )
            fallback_notes = []
            if result.get("category_fallback"):
                fallback_notes.append("category peers broadened across verticals (small within-vertical sample)")
            if result.get("vertical_fallback"):
                fallback_notes.append("vertical benchmark fell back to overall business data (small vertical sample)")
            st.caption(
                f"Benchmark peer context: {result.get('benchmark_vertical', result['vertical'])} / "
                f"{result.get('benchmark_category', result['category'])} · "
                f"Category peers: {result.get('category_peer_count', 0):,} · "
                f"Vertical peers: {result.get('vertical_peer_count', 0):,}"
                + (f" · Fallback: {'; '.join(fallback_notes)}" if fallback_notes else " · No fallback triggered.")
            )

            baseline = result["baseline"]
            st.markdown("##### Current program baseline")
            baseline_cols = st.columns(5)
            for i, (label, key) in enumerate([
                ("Leads", "leads"), ("Warm leads", "warm_leads"), ("Applications", "applications"),
                ("Enrollments", "enrollments"), ("L2E", "L2E"),
            ]):
                with baseline_cols[i]:
                    st.metric(label, _fmt_value(key, baseline.get(key)))

            st.markdown("##### Three-year gradual growth forecast")
            forecast = result["forecast"].copy()
            display_cols = [
                "Year", "Leads", "Warm leads", "Applications", "Enrollments",
                "Lead → warm lead", "Lead → application", "Application → enrollment",
                "L2E", "GSV", "Spend", "CPL", "CAC",
                "YoY lead growth", "YoY enrollment growth", "YoY GSV growth",
            ]
            display = forecast[display_cols].copy()
            for col in display.columns:
                if col != "Year":
                    key = {
                        "Lead → warm lead": "L2W",
                        "Lead → application": "L2A",
                        "Application → enrollment": "A2E",
                    }.get(col, col)
                    display[col] = display[col].map(lambda x, k=key: _fmt_value(k, x))
            st.dataframe(display, use_container_width=True, hide_index=True)

            # Translate the forecast into annual and monthly operating targets.
            st.markdown("##### Recommended budget & operating targets")
            action_plan = forecast.copy()
            action_plan["Annual marketing budget"] = action_plan["Spend"]
            action_plan["Monthly budget"] = action_plan["Spend"] / 12.0
            action_plan["Monthly lead target"] = action_plan["Leads"] / 12.0
            action_plan["Monthly application target"] = action_plan["Applications"] / 12.0
            action_plan["Monthly enrollment target"] = action_plan["Enrollments"] / 12.0
            action_cols = [
                "Year", "Annual marketing budget", "Monthly budget",
                "Leads", "Monthly lead target", "Applications",
                "Monthly application target", "Enrollments", "Monthly enrollment target",
                "CPL", "CAC", "GSV",
            ]
            action_display = action_plan[action_cols].copy()
            money_cols = {"Annual marketing budget", "Monthly budget", "CPL", "CAC"}
            count_cols = {
                "Leads", "Monthly lead target", "Applications", "Monthly application target",
                "Enrollments", "Monthly enrollment target",
            }
            for col in action_display.columns:
                if col == "Year":
                    continue
                if col in money_cols:
                    action_display[col] = action_display[col].map(
                        lambda v: f"₹{v:,.0f}" if pd.notna(v) else "N/A"
                    )
                elif col == "GSV":
                    action_display[col] = action_display[col].map(
                        lambda v: f"₹{v:,.2f} Cr" if pd.notna(v) else "N/A"
                    )
                elif col in count_cols:
                    action_display[col] = action_display[col].map(
                        lambda v: f"{v:,.0f}" if pd.notna(v) else "N/A"
                    )
            st.dataframe(action_display, use_container_width=True, hide_index=True)
            st.caption(
                "Budget is calculated from forecast leads × forecast CPL. Monthly figures are annual targets divided by 12 "
                "and should be treated as pacing guides, not fixed monthly seasonality."
            )

            st.markdown("##### Steps to take")
            st.caption(
                "These actions translate the model's annual targets into execution checkpoints for Marketing, Sales and Finance."
            )
            for _, plan_row in forecast.iterrows():
                year_label = str(plan_row.get("Year", "Year"))
                spend = plan_row.get("Spend", np.nan)
                leads_target = plan_row.get("Leads", np.nan)
                apps_target = plan_row.get("Applications", np.nan)
                enroll_target = plan_row.get("Enrollments", np.nan)
                warm_target = plan_row.get("Warm leads", np.nan)
                cpl_target = plan_row.get("CPL", np.nan)
                cac_target = plan_row.get("CAC", np.nan)
                l2w_target = plan_row.get("Lead → warm lead", np.nan)
                l2a_target = plan_row.get("Lead → application", np.nan)
                a2e_target = plan_row.get("Application → enrollment", np.nan)
                gsv_target = plan_row.get("GSV", np.nan)

                def _fmt_count(v):
                    return f"{v:,.0f}" if pd.notna(v) and np.isfinite(v) else "N/A"

                def _fmt_money(v):
                    return f"₹{v:,.0f}" if pd.notna(v) and np.isfinite(v) else "N/A"

                def _fmt_pct(v):
                    return f"{v:.1%}" if pd.notna(v) and np.isfinite(v) else "N/A"

                with st.expander(f"{year_label}: execution checklist", expanded=(year_label == "Year 1")):
                    steps = [
                        (
                            "1. Set and pace the marketing budget",
                            f"Approve an annual spend ceiling of {_fmt_money(spend)} "
                            f"(approximately {_fmt_money(spend / 12 if pd.notna(spend) else np.nan)} per month). "
                            "Review actual spend against this run-rate every week and reforecast monthly."
                        ),
                        (
                            "2. Deliver the acquisition target",
                            f"Generate {_fmt_count(leads_target)} leads across the year "
                            f"(approximately {_fmt_count(leads_target / 12 if pd.notna(leads_target) else np.nan)} per month), "
                            f"while keeping blended CPL at or below {_fmt_money(cpl_target)}. "
                            "Shift budget away from campaigns or sources exceeding the CPL guardrail after checking lead quality."
                        ),
                        (
                            "3. Improve lead quality and application conversion",
                            f"Target {_fmt_count(warm_target)} warm leads ({_fmt_pct(l2w_target)} lead-to-warm conversion) "
                            f"and {_fmt_count(apps_target)} applications ({_fmt_pct(l2a_target)} lead-to-application conversion). "
                            "Use faster lead follow-up, qualification, counselling and structured nurture for undecided prospects."
                        ),
                        (
                            "4. Improve application-to-enrollment conversion",
                            f"Convert applications at {_fmt_pct(a2e_target)} to achieve {_fmt_count(enroll_target)} enrollments. "
                            "Track application ageing, counselling completion, fee-payment drop-offs and admission follow-ups weekly."
                        ),
                        (
                            "5. Protect acquisition economics and revenue",
                            f"Use {_fmt_money(cac_target)} as the blended CAC planning ceiling and target "
                            f"{f'₹{gsv_target:,.2f} Cr' if pd.notna(gsv_target) and np.isfinite(gsv_target) else 'N/A'} GSV. "
                            "Review CAC, enrolment quality and realized revenue together before increasing spend."
                        ),
                    ]
                    for heading, detail in steps:
                        st.markdown(f"**{heading}**")
                        st.write(detail)

            if not result["diagnostics"].empty:
                st.markdown("##### Where the program needs to improve")
                st.dataframe(result["diagnostics"], use_container_width=True, hide_index=True)

            if not result["references"].empty:
                st.markdown("##### Medium-to-best peer evidence")
                st.dataframe(result["references"], use_container_width=True, hide_index=True)

            st.info(
                "Forecast method: the model learns from medium-to-best overall-business batches, "
                "then blends model estimates with category, vertical and overall peer benchmarks. "
                "The selected program closes 30%, 55% and 75% of its performance gap over Years 1–3. "
                "Small-denominator batches are excluded from rate-model training and peer benchmarks. "
                "Lead growth is anchored to the selected program's own pre-launch history and capped; "
                "when history is unavailable, volume is held flat. "
                "This is a model-assisted planning estimate and still requires formal time-based backtesting before budget commitments."
            )
