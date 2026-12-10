"""Shared app-wide chatbot context loader and evidence packer."""
from __future__ import annotations
import json, re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from source_filter import apply_source_filter

SUPPORTED_TABLES = {'.csv', '.xlsx', '.xls'}
METRIC_HINTS = {'leads','warm_leads','applications','enrollments','spends','gsv_cr','paid_leads','paid_enrollments','paid_spends','paid_gsv_cr','planned_budget','planned_lead','planned_application','planned_enrollment','program_fee','total_program_fees_f','program_fees_f','sales_ageing'}
GROUP_HINTS = {'category','tech_management','b_vertical_name','financial_year','program_status_f','program_tier','program_zone','program_state','program_city','business_line','program_type','program_class','mba_non_mba','degree_non_degree','institute_name_new','program_fee_bucket','free_paid','new_repeat'}

def _read_data_folder(data_dir: Path):
    tables, notes = [], []
    if not data_dir.exists(): return tables, [f'Data directory does not exist: {data_dir}']
    for path in sorted(data_dir.rglob('*')):
        if not path.is_file() or path.name.startswith('.'): continue
        suffix = path.suffix.lower()
        try:
            if suffix == '.csv': tables.append((str(path.relative_to(data_dir)), pd.read_csv(path, low_memory=False)))
            elif suffix in {'.xlsx','.xls'}:
                book = pd.ExcelFile(path)
                for sheet in book.sheet_names: tables.append((f'{path.relative_to(data_dir)} | sheet={sheet}', pd.read_excel(path, sheet_name=sheet)))
            elif suffix == '.json':
                payload=json.loads(path.read_text(encoding='utf-8'))
                notes.append(f'JSON data file {path.relative_to(data_dir)}:\n'+json.dumps(payload,ensure_ascii=False,default=str)[:14000])
            elif suffix in {'.md','.txt'}:
                notes.append(f'Reference file {path.relative_to(data_dir)}:\n'+path.read_text(encoding='utf-8',errors='replace')[:10000])
        except Exception as exc: notes.append(f'Could not load {path.name}: {exc}')
    return tables, notes

def _query_terms(question: str):
    terms=re.findall(r'[A-Za-z0-9_&.-]{3,}',str(question or ''))
    stop={'what','which','where','when','how','does','did','are','the','and','for','from','with','this','that','should','could','would','compare','show','tell','give','please','about','program','programs','category','analysis','data','table','performance','using'}
    return list(dict.fromkeys(t.lower() for t in terms if t.lower() not in stop))

def _dataset_summary(name: str, frame: pd.DataFrame) -> str:
    lines=[f'DATASET: {name}',f'Rows: {len(frame):,}; columns: {len(frame.columns):,}','Columns: '+', '.join(map(str,frame.columns))]
    numeric=frame.select_dtypes(include='number')
    if not numeric.empty:
        desc=numeric.describe().T[['count','mean','min','max']].round(3)
        lines.append('Full-dataset numeric summary (not filtered):\n'+desc.to_csv())
    groups=[c for c in frame.columns if str(c).lower() in GROUP_HINTS]
    metrics=[c for c in frame.columns if str(c).lower() in METRIC_HINTS]
    for group in groups[:4]:
        if metrics:
            temp=frame.copy()
            for col in metrics: temp[col]=pd.to_numeric(temp[col],errors='coerce')
            summary=temp.groupby(group,dropna=False)[metrics[:8]].sum(min_count=1).reset_index()
            if len(summary)<=35: lines.append(f'Full-dataset aggregation by {group}:\n{summary.to_csv(index=False)}')
    return '\n'.join(lines)

def _relevant_rows(name, frame, question, selected_code=None, max_rows=90):
    if frame.empty: return f'RELEVANT ROWS — {name}: no rows.'
    terms=_query_terms(question); selected_codes=set()
    if selected_code: selected_codes.add(str(selected_code).strip().lower())
    selected_codes.update(t.lower() for t in re.findall(r'\b[A-Z]{2,}[A-Z0-9_-]*_\d{1,}\b',question or ''))
    code_cols=[c for c in frame.columns if str(c).lower() in {'program_code','program_batch_code','previous_batch_code','fy26_program_code','fy25_program_code'}]
    mask=pd.Series(False,index=frame.index)
    if selected_codes:
        for col in code_cols: mask |= frame[col].astype(str).str.strip().str.lower().isin(selected_codes)
    text_cols=frame.select_dtypes(include=['object','string']).columns.tolist()
    for term in terms:
        if len(term)<4: continue
        term_mask=pd.Series(False,index=frame.index)
        for col in text_cols: term_mask |= frame[col].astype(str).str.lower().str.contains(re.escape(term),na=False,regex=True)
        if term_mask.any(): mask |= term_mask
    matched=frame.loc[mask]
    if matched.empty: matched=frame.head(max_rows); scope=f'first {len(matched)} rows (no direct query filter matched)'
    else: matched=matched.head(max_rows); scope=f'{len(matched)} query-matched rows shown'
    return f'RELEVANT ROWS — {name}\nScope: {scope}; source dataset has {len(frame):,} total rows.\n{matched.to_csv(index=False)}'

def _serialize_artifact(value: Any, label: str, limit=18000):
    try:
        if isinstance(value,pd.DataFrame): payload=f'{label} ({len(value)} rows):\n{value.head(100).to_csv(index=False)}'
        elif isinstance(value,pd.Series): payload=f'{label}:\n{value.to_string()}'
        elif isinstance(value,(dict,list,tuple)): payload=f'{label}:\n{json.dumps(value,ensure_ascii=False,default=str)}'
        else: payload=f'{label}:\n{str(value)}'
    except Exception as exc: payload=f'{label}: artifact could not be serialized ({exc})'
    return payload[:limit]

def build_universal_chat_context(data_dir: Path, question: str, session_state: Any, selected_program_code=None, source_filter="All", max_chars=145000) -> str:
    tables, notes = _read_data_folder(Path(data_dir))
    # Apply the same global source scope to every source-bearing table in chat context.
    filtered_tables = []
    for table_name, frame in tables:
        filtered_tables.append((table_name, apply_source_filter(frame, source_filter)))
    tables = filtered_tables
    overview = [
        "APP-WIDE BUSINESS INTELLIGENCE CONTEXT",
        "Use all supported CSV/Excel tables and JSON/reference files under data/. Dataset summaries cover full loaded files; row excerpts are query-scoped and must not be described as complete tables.",
        f"Current selected Program Analysis code: {selected_program_code or 'None'}. This is context only; do not filter by it unless the question asks for that program.",
        f"GLOBAL SOURCE FILTER: {source_filter}. Paid = google/facebook/linkedin/affiliate(s); Non Paid = all other source_created values. All source-bearing tables above are filtered to this scope.",
        f"Loaded tabular sources: {len(tables)}",
    ]
    summaries, row_evidence = [], []
    for name, frame in tables:
        summaries.append(_dataset_summary(name, frame))
        row_evidence.append(_relevant_rows(name, frame, question, selected_program_code, max_rows=55))

    # Put generated page reports before row excerpts so data volume cannot crowd them out.
    artifacts = []
    artifact_keys = [
        "analysis_text", "analysis_report", "source_analysis_result",
        "category_analysis_context", "category_analysis_result",
        "optimal_launch_analysis_result", "optimal_launch_forecast_context",
    ]
    for key in artifact_keys:
        value = session_state.get(key) if hasattr(session_state, "get") else None
        if value is not None and value != "" and value != [] and value != {}:
            artifacts.append(_serialize_artifact(value, f"GENERATED PAGE ANALYSIS — {key}", limit=22000))

    priority = "\n\n===== NEXT DATA / ANALYSIS SECTION =====\n\n".join(overview + summaries + artifacts + notes)
    evidence_text = "\n\n===== NEXT DATA / ANALYSIS SECTION =====\n\n".join(row_evidence)
    combined = priority + "\n\n===== QUERY-RELEVANT SOURCE ROWS =====\n\n" + evidence_text
    if len(combined) > max_chars:
        remaining = max(0, max_chars - len(priority) - 500)
        combined = priority + "\n\n===== QUERY-RELEVANT SOURCE ROWS =====\n\n" + evidence_text[:remaining]
        combined += "\n\nCONTEXT LIMITATION: Some query-relevant source rows were omitted to fit the model input budget. Full-dataset summaries and generated page analyses above are retained. Do not claim omitted rows were reviewed."
    return combined
