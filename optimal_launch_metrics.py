"""
Overall-business, peer-aware Optimal Launch Metrics engine.

The model uses the Category Analysis dataset (one consolidated row per program_code)
as its business-wide training and benchmarking source. It creates gradual, bounded
three-year targets for the next launch of the selected program.

Forecasts are planning estimates, not guarantees. Missing data is not treated as zero.
"""
from __future__ import annotations

import re
from pathlib import Path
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



# External India market indicators (source-backed; refreshed manually with dated research).
# The higher-education CAGR is used as a broad market-demand proxy for education programs.
INDIA_HIGHER_EDUCATION_CAGR = 0.081
INDIA_HIGHER_EDUCATION_SOURCE = "https://www.ibef.org/industry/education-presentation"
INDIA_ADVERTISING_GROWTH_2026 = 0.088
INDIA_ADVERTISING_SOURCE = "https://www.wppmedia.com/zh/news/this-year-next-year-india-midyear-2026"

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
    market_growth_rate: float = INDIA_HIGHER_EDUCATION_CAGR,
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
        "market_growth_source": INDIA_HIGHER_EDUCATION_SOURCE,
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


def render_optimal_launch_metrics(st, raw_df: pd.DataFrame, selected_code: str) -> None:
    """Render the overall-business, peer-aware three-year launch planning UI."""
    with st.container(border=True):
        st.markdown("### Optimal Launch Metrics")
        overall_df = load_overall_business_data()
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
            {str(v).strip() for v in overall_programs["tech_management"].dropna().tolist() if str(v).strip()},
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
        market_intel_enabled = st.checkbox(
            "Include India market growth in this program's launch forecast",
            value=False,
            key="optimal_market_intel_enabled",
            help="When enabled, blends the selected program's historical lead growth with India's higher-education market growth proxy. It does not retrain or filter the overall-business model.",
        )
        market_weight = 0.0
        if market_intel_enabled:
            market_weight = st.slider(
                "External market intelligence weightage",
                min_value=0,
                max_value=30,
                value=15,
                step=5,
                key="optimal_market_intel_weight",
                help="Share of the selected program's lead-growth assumption influenced by the external education-market growth proxy.",
            )
            st.caption(
                f"Additional market weightage applied to `{launch_selected_code}`: **{market_weight}%**. "
                f"India higher-education market growth proxy: **{INDIA_HIGHER_EDUCATION_CAGR:.1%} CAGR** "
                "(2024–2033, IBEF)."
            )
            st.caption(
                f"India advertising / marketing market growth: **{INDIA_ADVERTISING_GROWTH_2026:.1%} in 2026** "
                "(WPP Media mid-year forecast). This is contextual information, not the education-market "
                "growth rate used in the forecast blend."
            )
            st.caption(
                f"Sources: [IBEF – Education industry outlook]({INDIA_HIGHER_EDUCATION_SOURCE}) · "
                f"[WPP Media – India advertising forecast]({INDIA_ADVERTISING_SOURCE})"
            )

        if st.button("✦ Generate 3-Year Launch Plan", key="get_optimal_launch_metrics", type="primary", disabled=weight_total == 0):
            with st.spinner("Training on overall business data and building a gradual peer-aware launch plan..."):
                result = build_optimal_launch_recommendation(
                    overall_df,
                    launch_selected_code,
                    weights,
                    market_intel_enabled=market_intel_enabled,
                    market_weight=market_weight,
                    market_growth_rate=INDIA_HIGHER_EDUCATION_CAGR,
                )
            if result.get("error"):
                st.warning(result["error"])
                return

            st.markdown(f"#### Recommended launch plan for `{result['next_code']}`")
            if result.get("market_intel_enabled"):
                st.info(
                    f"External market intelligence is ON: **{result['market_weight_applied']:.0f}%** "
                    f"weight applied to the lead-growth assumption. "
                    f"Historical lead-growth signal: {result['historical_lead_growth']:.1%}; "
                    f"education-market proxy: {result['market_growth_rate']:.1%}; "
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
