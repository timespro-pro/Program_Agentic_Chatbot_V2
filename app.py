import base64
import html
import json
import re
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI

from agent import ask_agent
from universal_chat import build_universal_chat_context
from source_analysis import analyze_sources, format_source_analysis_markdown
from batch_analysis import analyze_batch_history, format_batch_analysis_markdown
from overall_program_analysis import build_overall_program_analysis, format_overall_program_fallback, build_section_performance_statuses
from analysis_cache import make_cache_key, get_cached_report, get_cache_diagnostic, put_cached_report, get_process_lock, cache_is_configured
from optimal_launch_metrics import render_optimal_launch_metrics
from source_filter import (
    apply_source_filter as apply_paid_non_paid_filter,
    normalize_source_columns,
    SOURCE_FILTER_OPTIONS,
)

from analysis_engine import (
    apply_source_filter as apply_complete_rows_filter,
    get_visual_report_data,
    _current_batch_codes,
)


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Program Performance Analysis Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# SESSION STATE
# =========================================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "analysis_report" not in st.session_state:
    st.session_state.analysis_report = None

if "analysis_text" not in st.session_state:
    st.session_state.analysis_text = None

if "selected_program" not in st.session_state:
    st.session_state.selected_program = None

if "selected_old_batch" not in st.session_state:
    st.session_state.selected_old_batch = None

if "source_analysis_result" not in st.session_state:
    st.session_state.source_analysis_result = None

if "source_popup_batches" not in st.session_state:
    st.session_state.source_popup_batches = []

if "source_popup_new_batch" not in st.session_state:
    st.session_state.source_popup_new_batch = None


# =========================================================
# BACKGROUND IMAGE LOADER
# =========================================================
# Keep these two PNG files in the same folder as app.py
# (or inside an assets/ folder) when deploying.
# The exact supplied images are used as the UI background.

APP_DIR = Path(__file__).resolve().parent


def _load_background_data_uri(filename):
    candidates = [
        APP_DIR / filename,
        APP_DIR / "assets" / filename,
    ]

    for image_path in candidates:
        try:
            if image_path.exists():
                encoded = base64.b64encode(
                    image_path.read_bytes()
                ).decode("utf-8")

                return f"data:image/png;base64,{encoded}"
        except Exception:
            continue

    return None


LIGHT_BACKGROUND_IMAGE = _load_background_data_uri(
    "light_mode_background.png"
)

DARK_BACKGROUND_IMAGE = _load_background_data_uri(
    "dark_mode_background.png"
)

# =========================================================
# THEME
# =========================================================

if st.session_state.dark_mode:

    TEXT = "#F7F9FF"
    TEXT_SECONDARY = "#B4C6ED"

    PAGE_BACKGROUND = (
        f'url("{DARK_BACKGROUND_IMAGE}") center center / cover no-repeat fixed'
        if DARK_BACKGROUND_IMAGE
        else """
        radial-gradient(
            ellipse 75% 72% at 50% 48%,
            #0D2B73 0%,
            #08215B 40%,
            #061845 70%,
            #061331 100%
        )
        """
    )

    CARD_BACKGROUND = "rgba(23, 48, 105, 0.42)"
    CARD_BORDER = "rgba(161, 187, 238, 0.32)"

    INPUT_BACKGROUND = "rgba(75, 96, 148, 0.42)"
    INPUT_BORDER = "rgba(178, 198, 236, 0.48)"

    ICON_BACKGROUND = "rgba(34, 77, 166, 0.55)"

    SOURCE_BUTTON_BACKGROUND = "rgba(8, 29, 72, 0.82)"

    CHAT_BACKGROUND = "rgba(52, 76, 132, 0.42)"
    CHAT_BORDER = "rgba(169, 193, 235, 0.40)"
    CHAT_TEXT = "#FFFFFF"
    CHAT_PREVIEW = "rgba(235, 242, 255, 0.68)"
    CHAT_BUTTON = "#FFFFFF"

else:

    TEXT = "#09255D"
    TEXT_SECONDARY = "#526A98"

    PAGE_BACKGROUND = (
        f'url("{LIGHT_BACKGROUND_IMAGE}") center center / cover no-repeat fixed'
        if LIGHT_BACKGROUND_IMAGE
        else """
        radial-gradient(
            ellipse 31% 29% at 7% 100%,
            rgba(48, 91, 207, 0.96) 0%,
            rgba(48, 91, 207, 0.68) 42%,
            rgba(48, 91, 207, 0.00) 78%
        ),

        linear-gradient(
            153deg,
            transparent 0%,
            transparent 60%,
            rgba(205, 185, 212, 0.86) 60%,
            rgba(205, 185, 212, 0.86) 100%
        ),

        linear-gradient(
            45deg,
            transparent 0%,
            transparent 83%,
            rgba(226, 55, 82, 0.95) 83%,
            rgba(226, 55, 82, 0.95) 100%
        ),

        radial-gradient(
            ellipse 58% 42% at 46% 3%,
            rgba(194, 204, 225, 0.92) 0%,
            rgba(219, 225, 239, 0.72) 55%,
            rgba(255, 255, 255, 0) 100%
        ),

        #FFFFFF
        """
    )

    CARD_BACKGROUND = "rgba(255, 255, 255, 0.58)"
    CARD_BORDER = "rgba(90, 119, 180, 0.32)"

    INPUT_BACKGROUND = "rgba(255, 255, 255, 0.64)"
    INPUT_BORDER = "rgba(91, 120, 179, 0.42)"

    ICON_BACKGROUND = "rgba(211, 225, 253, 0.86)"

    SOURCE_BUTTON_BACKGROUND = "rgba(7, 27, 70, 0.90)"

    CHAT_BACKGROUND = "rgba(255, 255, 255, 0.48)"
    CHAT_BORDER = "rgba(80, 110, 175, 0.30)"
    CHAT_TEXT = "#09255D"
    CHAT_PREVIEW = "rgba(35, 62, 112, 0.68)"
    CHAT_BUTTON = "#1768DA"


# =========================================================
# GLOBAL CSS
# =========================================================

st.markdown(
    f"""
<style>

#MainMenu {{
    visibility: hidden;
}}

footer {{
    visibility: hidden;
}}

header {{
    background: transparent !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
}}

[data-testid="stToolbar"] {{
    background: transparent !important;
}}

html,
body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {{
    background:
        {PAGE_BACKGROUND}
        !important;

    background-attachment: fixed !important;
    background-position: center center !important;
    background-repeat: no-repeat !important;
    background-size: cover !important;

    min-height: 100vh !important;
}}

[data-testid="stAppViewContainer"] > .main {{
    background: transparent !important;
}}

[data-testid="stAppViewContainer"] > .main > div {{
    background: transparent !important;
}}

.block-container {{
    max-width: 1350px !important;

    padding-top: 5px !important;
    padding-bottom: 70px !important;
}}


/* =====================================================
   LOGO
===================================================== */

.top-logo {{
    display: flex;
    align-items: center;
    height: 58px;
}}

.top-logo img {{
    width: 205px !important;
    max-width: 205px !important;
    height: auto !important;
}}

.logo-fallback {{
    color: {TEXT};
    font-size: 1.8rem;
    font-weight: 900;
    letter-spacing: -0.04em;
}}

.logo-fallback span {{
    color: #FF1D2D;
}}


/* =====================================================
   THEME TOGGLE
===================================================== */

[data-testid="stToggle"] {{
    width: 178px !important;
    min-height: 48px !important;

    display: flex !important;
    align-items: center !important;

    padding: 4px 9px !important;

    border-radius: 30px !important;

    background:
        rgba(255,255,255,0.16) !important;

    border:
        1px solid
        rgba(255,255,255,0.48) !important;

    box-shadow:
        0 8px 24px
        rgba(0,0,0,0.08) !important;

    backdrop-filter:
        blur(18px) !important;

    -webkit-backdrop-filter:
        blur(18px) !important;
}}

[data-testid="stToggle"] label {{
    width: 100% !important;

    min-height: 40px !important;

    display: flex !important;

    flex-direction: row-reverse !important;

    align-items: center !important;

    justify-content: space-between !important;

    gap: 10px !important;

    margin: 0 !important;

    color: {TEXT} !important;

    font-size: 0.88rem !important;

    font-weight: 750 !important;
}}

[data-testid="stToggle"] label p {{
    color: {TEXT} !important;

    font-size: 0.88rem !important;

    font-weight: 750 !important;

    margin: 0 !important;
}}


/* =====================================================
   TITLE
===================================================== */

.main-title {{
    color: {TEXT} !important;

    font-size: 2.72rem !important;

    line-height: 1.06 !important;

    font-weight: 900 !important;

    letter-spacing: -0.043em !important;

    margin-top: 8px !important;

    margin-bottom: 4px !important;
}}

.main-subtitle {{
    color: {TEXT_SECONDARY} !important;

    font-size: 1.12rem;

    line-height: 1.35;

    font-weight: 500;

    margin-top: 0;

    margin-bottom: 10px;
}}

.brand-accent {{
    width: 225px;

    height: 4px;

    border-radius: 10px;

    background:
        linear-gradient(
            90deg,
            #087BFF 0%,
            #087BFF 30%,
            #6B2BC7 58%,
            #FF202D 100%
        );

    margin-top: 9px;

    margin-bottom: 25px;
}}


/* =====================================================
   BUSINESS OBJECTIVE
===================================================== */

.objective-card {{
    display: flex;

    align-items: center;

    gap: 22px;

    min-height: 98px;

    padding: 15px 24px;

    border-radius: 16px;

    background:
        {CARD_BACKGROUND};

    border:
        1px solid
        {CARD_BORDER};

    box-shadow:
        0 12px 38px
        rgba(0,25,80,0.07);

    backdrop-filter:
        blur(20px);

    -webkit-backdrop-filter:
        blur(20px);

    margin-bottom: 24px;
}}

.objective-icon {{
    width: 63px;
    height: 63px;
    min-width: 63px;

    display: flex;
    align-items: center;
    justify-content: center;

    border-radius: 14px;

    background:
        {ICON_BACKGROUND};

    font-size: 34px;
}}

.objective-content {{
    display: flex;
    flex-direction: column;
    gap: 5px;
}}

.objective-title {{
    color: #1768DA !important;

    font-size: 0.79rem;

    font-weight: 900;

    letter-spacing: 0.08em;

    text-transform: uppercase;
}}

.objective-text {{
    color: {TEXT} !important;

    font-size: 0.95rem;

    line-height: 1.4;

    font-weight: 500;
}}


/* =====================================================
   PROGRAM SELECTION
===================================================== */

.selection-header {{
    display: flex;
    align-items: center;

    gap: 17px;

    margin-top: 2px;
    margin-bottom: 4px;
}}

.selection-bar {{
    width: 5px;
    min-width: 5px;

    height: 31px;

    border-radius: 8px;

    background:
        linear-gradient(
            180deg,
            #FF1727,
            #FF3944
        );
}}

.selection-title {{
    color: {TEXT} !important;

    font-size: 0.94rem;

    font-weight: 900;

    letter-spacing: 0.075em;

    text-transform: uppercase;
}}

.selection-description {{
    color: {TEXT_SECONDARY} !important;

    font-size: 0.91rem;

    margin-left: 22px;

    margin-bottom: 14px;
}}


/* =====================================================
   BATCH HEADINGS
===================================================== */

.batch-heading {{
    display: flex;
    align-items: center;

    gap: 10px;

    margin-bottom: 7px;
}}

.batch-icon {{
    width: 43px;
    height: 43px;
    min-width: 43px;

    border-radius: 12px;

    display: flex;
    align-items: center;
    justify-content: center;

    background:
        {ICON_BACKGROUND};

    font-size: 20px;
}}

.batch-title {{
    color: {TEXT} !important;

    font-size: 1rem;

    font-weight: 850 !important;
}}


/* =====================================================
   SELECTORS — GLASS STYLE IN LIGHT AND DARK MODE
===================================================== */

/* Widget containers remain clear */
div[data-testid="stSelectbox"],
div[data-testid="stMultiSelect"],
div[data-testid="stSelectbox"] > div,
div[data-testid="stMultiSelect"] > div {{
    background: transparent !important;
    background-color: transparent !important;
}}

/* Main visible dropdown surface — translucent blue glass */
div[data-testid="stSelectbox"] [data-baseweb="select"],
div[data-testid="stMultiSelect"] [data-baseweb="select"] {{
    min-height: 57px !important;
    width: 100% !important;
    border-radius: 13px !important;
    background: rgba(115, 157, 238, 0.16) !important;
    background-color: rgba(115, 157, 238, 0.16) !important;
    border: 1px solid rgba(220, 233, 255, 0.42) !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.12),
        0 8px 24px rgba(0, 10, 45, 0.16) !important;
    backdrop-filter: blur(22px) saturate(155%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(155%) !important;
    transition: background 0.18s ease, border-color 0.18s ease,
                box-shadow 0.18s ease !important;
}}

/* Clear BaseWeb inner layers that otherwise appear opaque */
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"],
div[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] [data-baseweb="select"] [role="combobox"] {{
    background: transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
}}

/* Hover/focus preserve translucent glass */
div[data-testid="stSelectbox"] [data-baseweb="select"]:hover,
div[data-testid="stMultiSelect"] [data-baseweb="select"]:hover {{
    background: rgba(135, 173, 245, 0.22) !important;
    border-color: rgba(225, 237, 255, 0.68) !important;
}}

div[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
div[data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within {{
    border-color: rgba(205, 222, 255, 0.95) !important;
    box-shadow: 0 0 0 1px rgba(205, 222, 255, 0.28),
                0 10px 25px rgba(0, 15, 60, 0.13) !important;
}}

/* Readable labels, values, icons */
div[data-testid="stSelectbox"] [data-baseweb="select"] span,
div[data-testid="stSelectbox"] [data-baseweb="select"] input,
div[data-testid="stMultiSelect"] [data-baseweb="select"] span,
div[data-testid="stMultiSelect"] [data-baseweb="select"] input {{
    background: transparent !important;
    color: inherit !important;
    -webkit-text-fill-color: currentColor !important;
}}

div[data-testid="stSelectbox"] [data-baseweb="select"] svg,
div[data-testid="stMultiSelect"] [data-baseweb="select"] svg {{
    background: transparent !important;
    fill: currentColor !important;
}}
/* =====================================================
   DROPDOWN
===================================================== */

[data-baseweb="popover"] {{
    background: rgba(10, 30, 78, 0.88) !important;
    border: 1px solid rgba(210, 228, 255, 0.28) !important;
    border-radius: 13px !important;
    box-shadow: 0 18px 42px rgba(0, 8, 38, 0.32) !important;
    backdrop-filter: blur(22px) saturate(150%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(150%) !important;
    overflow: hidden !important;
}}

[data-baseweb="popover"] [role="option"] {{
    color: #F4F7FF !important;
    background: transparent !important;
}}

[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] {{
    color: #FFFFFF !important;
    background: rgba(112, 151, 235, 0.28) !important;
}}


/* =====================================================
   ACTION BUTTONS
===================================================== */

div[data-testid="stButton"] {{
    width: 100% !important;
}}

div[data-testid="stButton"]
> button {{
    min-height: 65px !important;

    width: 100% !important;

    border-radius: 13px !important;

    font-size: 0.94rem !important;

    font-weight: 800 !important;

    transition:
        transform 0.15s ease,
        filter 0.15s ease !important;
}}

div[data-testid="stButton"]
> button[kind="secondary"] {{
    background:
        {SOURCE_BUTTON_BACKGROUND} !important;

    color: #FFFFFF !important;

    border:
        1px solid
        rgba(157,184,237,0.65) !important;

    box-shadow:
        0 10px 25px
        rgba(0,15,60,0.13) !important;
}}

div[data-testid="stButton"]
> button[kind="secondary"] p {{
    color: #FFFFFF !important;
}}

div[data-testid="stButton"]
> button[kind="primary"] {{
    background:
        linear-gradient(
            105deg,
            #FF2938 0%,
            #FF3042 50%,
            #FF2533 100%
        ) !important;

    color: #FFFFFF !important;

    border: none !important;

    box-shadow:
        0 11px 28px
        rgba(255,31,49,0.24) !important;
}}

div[data-testid="stButton"]
> button[kind="primary"] p {{
    color: #FFFFFF !important;
}}

div[data-testid="stButton"]
> button:hover {{
    transform: translateY(-1px) !important;
}}


/* =====================================================
   STRUCTURED PERFORMANCE OUTPUT
===================================================== */

.comparison-header {{
    margin-top: 30px;
    margin-bottom: 17px;
}}

.comparison-title {{
    color: {TEXT};

    font-size: 1.18rem;

    font-weight: 900;

    line-height: 1.3;
}}

.comparison-title span {{
    color: {TEXT_SECONDARY};

    font-weight: 650;
}}

.comparison-subtitle {{
    color: {TEXT_SECONDARY};

    font-size: 0.78rem;

    margin-top: 8px;

    font-weight: 550;
}}


/* =====================================================
   KPI CARDS
===================================================== */

.metric-card {{
    min-height: 120px;

    padding: 17px 16px;

    border-radius: 15px;

    border: 1px solid
        rgba(255,255,255,0.32);

    backdrop-filter:
        blur(18px);

    -webkit-backdrop-filter:
        blur(18px);

    box-shadow:
        0 8px 25px
        rgba(0,25,80,0.06);

    margin-bottom: 12px;
}}

.metric-card.neutral {{
    background:
        rgba(255,255,255,0.34);
}}

.metric-card.danger {{
    background:
        rgba(255,238,241,0.78);

    border-color:
        rgba(255,70,80,0.35);
}}

.metric-card.success {{
    background:
        rgba(233,249,241,0.78);

    border-color:
        rgba(30,170,105,0.30);
}}

.metric-label {{
    color: {TEXT};

    font-size: 0.72rem;

    font-weight: 900;

    letter-spacing: 0.075em;

    margin-bottom: 10px;
}}

.metric-values {{
    display: flex;

    align-items: baseline;

    gap: 7px;

    white-space: nowrap;
}}

.metric-current {{
    color: {TEXT};

    font-size: 1.02rem;

    font-weight: 900;
}}

.metric-vs {{
    color: {TEXT_SECONDARY};

    font-size: 0.68rem;

    font-weight: 650;
}}

.metric-delta {{
    margin-top: 9px;

    font-size: 0.75rem;

    font-weight: 800;
}}

.metric-delta.danger {{
    color: #FF1727;
}}

.metric-delta.success {{
    color: #008B62;
}}

.metric-delta.neutral {{
    color: {TEXT_SECONDARY};
}}


/* =====================================================
   PERFORMANCE PANELS
===================================================== */

.performance-panel {{
    min-height: 145px;

    padding: 19px 20px;

    border-radius: 16px;

    margin-top: 23px;

    margin-bottom: 16px;

    backdrop-filter:
        blur(18px);

    -webkit-backdrop-filter:
        blur(18px);

    box-shadow:
        0 10px 30px
        rgba(0,25,80,0.06);
}}

.decline-panel {{
    background:
        rgba(255,230,234,0.84);

    border:
        1px solid
        rgba(255,72,90,0.34);
}}

.decline-label {{
    color: #FF1727 !important;
}}

.positive-panel {{
    background:
        rgba(229,248,239,0.84);

    border:
        1px solid
        rgba(0,153,100,0.25);
}}

.positive-label {{
    color: #008B62 !important;
}}

.neutral-panel {{
    background:
        rgba(255,255,255,0.42);

    border:
        1px solid
        rgba(100,130,180,0.25);
}}

.panel-label {{
    font-size: 0.73rem;

    font-weight: 900;

    letter-spacing: 0.075em;

    margin-bottom: 12px;
}}

.panel-title {{
    color: {TEXT};

    font-size: 0.95rem;

    font-weight: 850;

    line-height: 1.45;

    margin-bottom: 10px;
}}

.decline-panel .panel-title {{
    color: #A30F1D;
}}

.positive-panel .panel-title {{
    color: #007654;
}}

.panel-point {{
    color: #A30F1D;

    font-size: 0.75rem;

    line-height: 1.65;

    font-weight: 600;
}}


/* =====================================================
   AI BUSINESS DIAGNOSIS
===================================================== */

.ai-diagnosis-wrap {{
    margin-top: 26px;

    margin-bottom: 28px;
}}

.ai-diagnosis-header {{
    display: flex;

    align-items: center;

    gap: 11px;

    margin-bottom: 14px;
}}

.ai-diagnosis-icon {{
    width: 39px;

    height: 39px;

    min-width: 39px;

    display: flex;

    align-items: center;

    justify-content: center;

    border-radius: 11px;

    background:
        linear-gradient(
            135deg,
            rgba(31,111,235,0.20),
            rgba(123,45,190,0.20)
        );

    font-size: 20px;
}}

.ai-diagnosis-title {{
    color: {TEXT};

    font-size: 1.08rem;

    font-weight: 900;
}}

.ai-diagnosis-subtitle {{
    color: {TEXT_SECONDARY};

    font-size: 0.75rem;

    margin-top: 2px;
}}


/* =====================================================
   AI SECTION CARDS
===================================================== */

.ai-section {{
    border-radius: 15px;

    padding: 16px 18px;

    margin-bottom: 12px;

    background:
        {CARD_BACKGROUND};

    border:
        1px solid
        {CARD_BORDER};

    backdrop-filter:
        blur(17px);

    -webkit-backdrop-filter:
        blur(17px);

    box-shadow:
        0 7px 22px
        rgba(0,25,80,0.045);
}}

.ai-section-title {{
    color: {TEXT};

    font-size: 0.78rem;

    font-weight: 900;

    letter-spacing: 0.055em;

    text-transform: uppercase;

    margin-bottom: 9px;
}}

.ai-section-body {{
    color: {TEXT};

    font-size: 0.82rem;

    line-height: 1.58;
}}

.ai-section-body strong {{
    color: {TEXT};

    font-weight: 850;
}}

.ai-section-body ul {{
    margin-top: 5px;

    margin-bottom: 3px;

    padding-left: 19px;
}}

.ai-section-body li {{
    margin-bottom: 5px;
}}


/* =====================================================
   SPECIAL AI CARDS
===================================================== */

.ai-section.executive {{
    border-left:
        4px solid #1768DA;
}}

.ai-section.negative {{
    background:
        rgba(255,236,239,0.68);

    border:
        1px solid
        rgba(255,75,92,0.28);

    border-left:
        4px solid #FF2638;
}}

.ai-section.positive {{
    background:
        rgba(232,249,240,0.68);

    border:
        1px solid
        rgba(0,150,100,0.22);

    border-left:
        4px solid #00A06B;
}}

.ai-section.warning {{
    background:
        rgba(255,246,225,0.72);

    border:
        1px solid
        rgba(236,161,32,0.28);

    border-left:
        4px solid #E69A18;
}}

.ai-section.actions {{
    background:
        rgba(235,241,255,0.64);

    border:
        1px solid
        rgba(48,100,210,0.25);

    border-left:
        4px solid #316BDB;
}}


/* =====================================================
   AI INLINE METRICS
===================================================== */

.ai-number {{
    font-weight: 900;

    color: {TEXT};
}}

.ai-red {{
    color: #E31C2B;

    font-weight: 850;
}}

.ai-green {{
    color: #00865E;

    font-weight: 850;
}}


/* =====================================================
   DARK MODE AI
===================================================== */

[data-testid="stAppViewContainer"]
.metric-card {{
    background:
        rgba(35,61,120,0.48);

    border-color:
        rgba(165,191,237,0.28);
}}

[data-testid="stAppViewContainer"]
.metric-card.danger {{
    background:
        rgba(101,38,55,0.44);

    border-color:
        rgba(255,106,120,0.38);
}}

[data-testid="stAppViewContainer"]
.metric-card.success {{
    background:
        rgba(24,91,75,0.42);

    border-color:
        rgba(85,208,155,0.30);
}}

[data-testid="stAppViewContainer"]
.decline-panel {{
    background:
        rgba(101,34,49,0.55);

    border-color:
        rgba(255,100,115,0.38);
}}

[data-testid="stAppViewContainer"]
.decline-panel .panel-title,
[data-testid="stAppViewContainer"]
.decline-panel .panel-point {{
    color:
        #FF9AA5;
}}

[data-testid="stAppViewContainer"]
.positive-panel {{
    background:
        rgba(21,92,70,0.50);

    border-color:
        rgba(82,208,157,0.30);
}}

[data-testid="stAppViewContainer"]
.positive-panel .panel-title {{
    color:
        #7BE3BC;
}}

[data-testid="stAppViewContainer"]
.ai-section.negative {{
    background:
        rgba(101,34,49,0.43);
}}

[data-testid="stAppViewContainer"]
.ai-section.positive {{
    background:
        rgba(21,92,70,0.42);
}}

[data-testid="stAppViewContainer"]
.ai-section.warning {{
    background:
        rgba(105,77,29,0.40);
}}

[data-testid="stAppViewContainer"]
.ai-section.actions {{
    background:
        rgba(31,65,125,0.42);
}}


/* =====================================================
   CHAT SECTION
===================================================== */

.chat-shell {{
    margin-top: 32px;

    padding: 16px 19px 8px;

    border-radius: 16px;

    background:
        {CARD_BACKGROUND};

    border:
        1px solid
        {CARD_BORDER};

    backdrop-filter:
        blur(18px);

    -webkit-backdrop-filter:
        blur(18px);
}}

.chat-heading {{
    color: {TEXT} !important;

    font-size: 1rem;

    font-weight: 900;
}}

.chat-description {{
    color: {TEXT_SECONDARY} !important;

    font-size: 0.78rem;

    margin-top: 2px;
}}


/* =====================================================
   CHAT OUTER TRANSPARENCY
===================================================== */

[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"],
.stChatFloatingInputContainer {{
    background:
        transparent !important;

    background-color:
        transparent !important;

    background-image:
        none !important;

    border:
        none !important;

    box-shadow:
        none !important;

    backdrop-filter:
        none !important;

    -webkit-backdrop-filter:
        none !important;
}}

[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div,
[data-testid="stBottomBlockContainer"] > div,
.stChatFloatingInputContainer > div,
.stChatFloatingInputContainer > div > div {{
    background:
        transparent !important;

    background-color:
        transparent !important;

    border:
        none !important;

    box-shadow:
        none !important;
}}

[data-testid="stBottomBlockContainer"] {{
    padding-top: 8px !important;

    padding-bottom: 10px !important;
}}


/* =====================================================
   CHAT INPUT
===================================================== */

[data-testid="stChatInput"] {{
    background:
        transparent !important;

    background-color:
        transparent !important;

    border:
        none !important;

    box-shadow:
        none !important;

    padding:
        0 !important;

    width:
        calc(100% - 150px) !important;

    margin-left:
        auto !important;

    margin-right:
        auto !important;

    max-width:
        100% !important;
}}

[data-testid="stChatInput"] > div {{
    position:
        relative !important;

    width:
        100% !important;

    min-height:
        56px !important;

    border-radius:
        15px !important;

    background:
        {CHAT_BACKGROUND} !important;

    border:
        1px solid
        {CHAT_BORDER} !important;

    box-shadow:
        0 8px 28px
        rgba(0,20,70,0.08) !important;

    backdrop-filter:
        blur(20px)
        saturate(125%) !important;

    -webkit-backdrop-filter:
        blur(20px)
        saturate(125%) !important;

    overflow:
        hidden !important;
}}

[data-testid="stChatInput"] textarea {{
    background:
        transparent !important;

    color:
        {CHAT_TEXT} !important;

    -webkit-text-fill-color:
        {CHAT_TEXT} !important;

    border:
        none !important;

    outline:
        none !important;

    box-shadow:
        none !important;

    font-size:
        0.92rem !important;

    caret-color:
        {CHAT_TEXT} !important;
}}

[data-testid="stChatInput"]
textarea::placeholder {{
    color:
        transparent !important;

    opacity:
        0 !important;
}}

[data-testid="stChatInput"] > div::before {{
    content:
        "Why is CAC increasing for EPHM_05?";

    position:
        absolute;

    left:
        30px;

    top:
        50%;

    transform:
        translateY(-50%);

    pointer-events:
        none;

    z-index:
        5;

    color:
        {CHAT_PREVIEW};

    font-size:
        0.91rem;

    font-weight:
        500;

    white-space:
        nowrap;

    overflow:
        hidden;

    max-width:
        calc(100% - 105px);

    animation:
        chatQuestionCycle
        15s
        infinite;
}}

@keyframes chatQuestionCycle {{

    0% {{
        content:
            "Why is CAC increasing for EPHM_05?";
        opacity: 0;
    }}

    3% {{
        content:
            "Why is CAC increasing for EPHM_05?";
        opacity: 1;
    }}

    17% {{
        content:
            "Why is CAC increasing for EPHM_05?";
        opacity: 1;
    }}

    20% {{
        opacity: 0;
    }}

    20.01% {{
        content:
            "Which programs are driving the overall decline?";
        opacity: 0;
    }}

    23% {{
        opacity: 1;
    }}

    37% {{
        opacity: 1;
    }}

    40% {{
        opacity: 0;
    }}

    40.01% {{
        content:
            "Which acquisition sources are underperforming?";
        opacity: 0;
    }}

    43% {{
        opacity: 1;
    }}

    57% {{
        opacity: 1;
    }}

    60% {{
        opacity: 0;
    }}

    60.01% {{
        content:
            "Is the issue volume, conversion, CPL or CAC?";
        opacity: 0;
    }}

    63% {{
        opacity: 1;
    }}

    77% {{
        opacity: 1;
    }}

    80% {{
        opacity: 0;
    }}

    80.01% {{
        content:
            "Which programs are performing below plan?";
        opacity: 0;
    }}

    83% {{
        opacity: 1;
    }}

    97% {{
        opacity: 1;
    }}

    100% {{
        opacity: 0;
    }}
}}

[data-testid="stChatInput"]
> div:has(textarea:focus)::before {{
    opacity:
        0 !important;
}}

[data-testid="stChatInput"] button {{
    background:
        transparent !important;

    border:
        none !important;

    box-shadow:
        none !important;

    color:
        {CHAT_BUTTON} !important;
}}

[data-testid="stChatInput"] button svg {{
    color:
        {CHAT_BUTTON} !important;

    fill:
        {CHAT_BUTTON} !important;
}}


/* =====================================================
   MOBILE
===================================================== */

@media (max-width: 900px) {{

    .block-container {{
        padding-top:
            4px !important;
    }}

    .main-title {{
        font-size:
            2.1rem !important;
    }}

    .top-logo img {{
        width:
            170px !important;
    }}

    .objective-card {{
        gap:
            14px;

        padding:
            14px;
    }}

    [data-testid="stChatInput"] {{
        width:
            calc(100% - 40px) !important;
    }}

    [data-testid="stChatInput"] > div::before {{
        left:
            20px;

        font-size:
            0.82rem;

        max-width:
            calc(100% - 75px);
    }}
}}


/* =====================================================
   GLASS STATUS CARD OVERRIDE
   Glass surface + strong status border + inner color hue.
   Existing layout, spacing and structure unchanged.
===================================================== */

/* ---------------------------------------------------------
   SHARED GLASS SURFACE
--------------------------------------------------------- */

.metric-card,
.performance-panel,
.ai-section {{
    background:
        {CARD_BACKGROUND} !important;

    backdrop-filter:
        blur(20px)
        saturate(135%) !important;

    -webkit-backdrop-filter:
        blur(20px)
        saturate(135%) !important;

    box-shadow:
        inset 0 1px 0
            rgba(255,255,255,0.72),
        inset 0 -1px 0
            rgba(255,255,255,0.18),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}


/* ---------------------------------------------------------
   KPI CARDS
--------------------------------------------------------- */

.metric-card {{
    border-width:
        2px !important;

    border-style:
        solid !important;

    border-radius:
        17px !important;

    position:
        relative;

    overflow:
        hidden;

    transition:
        transform 0.18s ease,
        box-shadow 0.18s ease,
        border-color 0.18s ease;
}}


/* subtle glass highlight */

.metric-card::after {{
    content:
        "";

    position:
        absolute;

    inset:
        0;

    pointer-events:
        none;

    border-radius:
        inherit;

    background:
        linear-gradient(
            135deg,
            rgba(255,255,255,0.22),
            rgba(255,255,255,0.00) 48%
        );

    opacity:
        0.65;
}}


/* Neutral / blue */

.metric-card.neutral {{
    border-color:
        #1768DA !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(23,104,218,0.16),
        inset 0 0 28px
            rgba(23,104,218,0.075),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.metric-card.neutral .metric-label {{
    color:
        #1768DA !important;
}}


/* Negative / red */

.metric-card.danger {{
    border-color:
        #E31C2B !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(227,28,43,0.16),
        inset 0 0 30px
            rgba(227,28,43,0.075),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.metric-card.danger .metric-label,
.metric-card.danger .metric-delta {{
    color:
        #E31C2B !important;
}}


/* Positive / green */

.metric-card.success {{
    border-color:
        #00A06B !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(0,160,107,0.16),
        inset 0 0 30px
            rgba(0,160,107,0.075),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.metric-card.success .metric-label,
.metric-card.success .metric-delta {{
    color:
        #00865E !important;
}}


/* Warning / yellow */

.metric-card.warning {{
    border-color:
        #E69A18 !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(230,154,24,0.16),
        inset 0 0 30px
            rgba(230,154,24,0.075),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.metric-card.warning .metric-label,
.metric-card.warning .metric-delta {{
    color:
        #C47B00 !important;
}}


/* KPI values stay readable */

.metric-current {{
    color:
        {TEXT} !important;
}}

.metric-vs {{
    color:
        {TEXT_SECONDARY} !important;
}}


/* KPI hover */

.metric-card:hover {{
    transform:
        translateY(-2px);

    box-shadow:
        inset 0 0 0 1px
            rgba(255,255,255,0.24),
        inset 0 0 32px
            rgba(255,255,255,0.045),
        0 16px 38px
            rgba(0,25,80,0.12) !important;
}}


/* ---------------------------------------------------------
   PERFORMANCE PANELS
--------------------------------------------------------- */

.performance-panel {{
    border-width:
        2px !important;

    border-style:
        solid !important;

    border-radius:
        18px !important;
}}


/* Red / deterioration */

.decline-panel {{
    background:
        linear-gradient(
            135deg,
            rgba(255,23,39,0.055),
            rgba(255,255,255,0.00) 62%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #E31C2B !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(227,28,43,0.15),
        inset 0 0 34px
            rgba(227,28,43,0.065),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.decline-panel .panel-label {{
    color:
        #E31C2B !important;
}}

.decline-panel .panel-title,
.decline-panel .panel-point {{
    color:
        #B51222 !important;
}}


/* Green / positive */

.positive-panel {{
    background:
        linear-gradient(
            135deg,
            rgba(0,160,107,0.055),
            rgba(255,255,255,0.00) 62%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #00A06B !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(0,160,107,0.15),
        inset 0 0 34px
            rgba(0,160,107,0.065),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.positive-panel .panel-label {{
    color:
        #00865E !important;
}}

.positive-panel .panel-title,
.positive-panel .panel-point {{
    color:
        #007654 !important;
}}


/* Blue / neutral */

.neutral-panel {{
    background:
        linear-gradient(
            135deg,
            rgba(23,104,218,0.045),
            rgba(255,255,255,0.00) 62%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #1768DA !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(23,104,218,0.13),
        inset 0 0 32px
            rgba(23,104,218,0.055),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}

.neutral-panel .panel-label {{
    color:
        #1768DA !important;
}}

.neutral-panel .panel-title,
.neutral-panel .panel-point {{
    color:
        {TEXT} !important;
}}


/* Yellow / warning */

.warning-panel {{
    background:
        linear-gradient(
            135deg,
            rgba(230,154,24,0.055),
            rgba(255,255,255,0.00) 62%
        ),
        {CARD_BACKGROUND} !important;

    border:
        2px solid #E69A18 !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(230,154,24,0.14),
        inset 0 0 32px
            rgba(230,154,24,0.06),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 12px 34px
            rgba(0,25,80,0.08) !important;
}}


/* ---------------------------------------------------------
   AI DIAGNOSIS CARDS
--------------------------------------------------------- */

.ai-section {{
    border-width:
        2px !important;

    border-style:
        solid !important;

    border-radius:
        17px !important;

    position:
        relative;

    overflow:
        hidden;
}}


/* Blue / executive */

.ai-section.executive {{
    background:
        linear-gradient(
            135deg,
            rgba(23,104,218,0.045),
            rgba(255,255,255,0.00) 65%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #1768DA !important;

    border-left-width:
        5px !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(23,104,218,0.13),
        inset 0 0 30px
            rgba(23,104,218,0.055),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 10px 30px
            rgba(0,25,80,0.08) !important;
}}

.ai-section.executive .ai-section-title {{
    color:
        #1768DA !important;
}}


/* Red / negative */

.ai-section.negative {{
    background:
        linear-gradient(
            135deg,
            rgba(227,28,43,0.055),
            rgba(255,255,255,0.00) 65%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #E31C2B !important;

    border-left-width:
        5px !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(227,28,43,0.14),
        inset 0 0 30px
            rgba(227,28,43,0.065),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 10px 30px
            rgba(0,25,80,0.08) !important;
}}

.ai-section.negative .ai-section-title {{
    color:
        #E31C2B !important;
}}

.ai-section.negative .ai-section-body strong {{
    color:
        #C51D2C !important;
}}


/* Green / positive */

.ai-section.positive {{
    background:
        linear-gradient(
            135deg,
            rgba(0,160,107,0.055),
            rgba(255,255,255,0.00) 65%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #00A06B !important;

    border-left-width:
        5px !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(0,160,107,0.14),
        inset 0 0 30px
            rgba(0,160,107,0.065),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 10px 30px
            rgba(0,25,80,0.08) !important;
}}

.ai-section.positive .ai-section-title {{
    color:
        #00865E !important;
}}

.ai-section.positive .ai-section-body strong {{
    color:
        #00865E !important;
}}


/* Yellow / warning */

.ai-section.warning {{
    background:
        linear-gradient(
            135deg,
            rgba(230,154,24,0.055),
            rgba(255,255,255,0.00) 65%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #E69A18 !important;

    border-left-width:
        5px !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(230,154,24,0.14),
        inset 0 0 30px
            rgba(230,154,24,0.06),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 10px 30px
            rgba(0,25,80,0.08) !important;
}}

.ai-section.warning .ai-section-title {{
    color:
        #C47B00 !important;
}}

.ai-section.warning .ai-section-body strong {{
    color:
        #B86F00 !important;
}}


/* Blue / actions */

.ai-section.actions {{
    background:
        linear-gradient(
            135deg,
            rgba(49,107,219,0.045),
            rgba(255,255,255,0.00) 65%
        ),
        {CARD_BACKGROUND} !important;

    border-color:
        #316BDB !important;

    border-left-width:
        5px !important;

    box-shadow:
        inset 0 0 0 1px
            rgba(49,107,219,0.13),
        inset 0 0 30px
            rgba(49,107,219,0.055),
        inset 0 1px 0
            rgba(255,255,255,0.72),
        0 10px 30px
            rgba(0,25,80,0.08) !important;
}}

.ai-section.actions .ai-section-title {{
    color:
        #1768DA !important;
}}

.ai-section.actions .ai-section-body strong {{
    color:
        #1768DA !important;
}}


/* AI body text */

.ai-section-body {{
    color:
        {TEXT} !important;
}}

.ai-section-body strong {{
    color:
        {TEXT} !important;
}}


/* ---------------------------------------------------------
   DARK MODE GLASS TUNING
   Keeps the same colored borders while using the dark
   background image underneath the translucent cards.
--------------------------------------------------------- */

[data-testid="stAppViewContainer"] .metric-card,
[data-testid="stAppViewContainer"] .performance-panel,
[data-testid="stAppViewContainer"] .ai-section {{
    box-shadow:
        inset 0 1px 0
            rgba(255,255,255,0.18),
        inset 0 -1px 0
            rgba(0,0,0,0.12),
        0 12px 34px
            rgba(0,0,0,0.18) !important;
}}

[data-testid="stAppViewContainer"] .metric-card::after {{
    background:
        linear-gradient(
            135deg,
            rgba(255,255,255,0.08),
            rgba(255,255,255,0.00) 48%
        );

    opacity:
        0.45;
}}


/* =========================================================
   PREMIUM KPI CARD TREATMENT
========================================================= */

.metric-card {{
    min-height: 128px !important;
    padding: 16px 16px 14px !important;
    border-radius: 17px !important;
    position: relative !important;
    overflow: hidden !important;
    border-width: 1.5px !important;

    background:
        linear-gradient(
            135deg,
            rgba(255,255,255,0.72) 0%,
            rgba(255,255,255,0.34) 48%,
            rgba(255,255,255,0.22) 100%
        ) !important;

    backdrop-filter: blur(22px) saturate(145%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(145%) !important;

    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.82),
        inset 0 -1px 0 rgba(255,255,255,0.20),
        0 10px 30px rgba(20,45,110,0.10) !important;

    transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}}

.metric-card::before {{
    content: "";
    position: absolute;
    inset: -35% -12% -45% 28%;
    pointer-events: none;
    border-radius: 50%;
    filter: blur(22px);
    opacity: 0.80;
    z-index: 0;
}}

.metric-card::after {{
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
    background: linear-gradient(
        125deg,
        rgba(255,255,255,0.34) 0%,
        rgba(255,255,255,0.00) 43%,
        rgba(255,255,255,0.10) 100%
    );
    z-index: 0;
}}

.metric-card > * {{
    position: relative;
    z-index: 2;
}}

.metric-card.danger {{
    border-color: rgba(255,57,76,0.72) !important;
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.76) 0%,
        rgba(255,242,246,0.46) 46%,
        rgba(255,210,221,0.30) 100%
    ) !important;
    box-shadow:
        inset 0 0 0 1px rgba(255,73,94,0.10),
        inset 0 0 38px rgba(255,73,94,0.085),
        inset 0 1px 0 rgba(255,255,255,0.90),
        0 10px 30px rgba(255,49,72,0.12) !important;
}}

.metric-card.danger::before {{
    background: radial-gradient(
        circle at 78% 76%,
        rgba(255,62,92,0.24) 0%,
        rgba(255,62,92,0.09) 36%,
        transparent 70%
    );
}}

.metric-card.success {{
    border-color: rgba(0,177,133,0.70) !important;
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.76) 0%,
        rgba(236,255,251,0.48) 46%,
        rgba(188,246,231,0.30) 100%
    ) !important;
    box-shadow:
        inset 0 0 0 1px rgba(0,171,130,0.10),
        inset 0 0 38px rgba(0,171,130,0.085),
        inset 0 1px 0 rgba(255,255,255,0.90),
        0 10px 30px rgba(0,164,126,0.11) !important;
}}

.metric-card.success::before {{
    background: radial-gradient(
        circle at 78% 76%,
        rgba(0,192,151,0.25) 0%,
        rgba(0,192,151,0.09) 36%,
        transparent 70%
    );
}}

.metric-card.neutral {{
    border-color: rgba(61,125,224,0.60) !important;
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.76) 0%,
        rgba(239,247,255,0.46) 48%,
        rgba(211,228,255,0.30) 100%
    ) !important;
    box-shadow:
        inset 0 0 0 1px rgba(61,125,224,0.08),
        inset 0 0 38px rgba(61,125,224,0.07),
        inset 0 1px 0 rgba(255,255,255,0.90),
        0 10px 30px rgba(30,80,160,0.10) !important;
}}

.metric-card.neutral::before {{
    background: radial-gradient(
        circle at 78% 76%,
        rgba(74,139,240,0.20) 0%,
        rgba(74,139,240,0.07) 36%,
        transparent 70%
    );
}}

.metric-topline {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-height: 34px;
}}

.metric-icon {{
    width: 35px;
    height: 35px;
    min-width: 35px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: rgba(255,255,255,0.46);
    border: 1px solid rgba(255,255,255,0.72);
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.88),
        0 3px 10px rgba(30,50,100,0.06);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}}

.metric-icon svg {{
    width: 18px;
    height: 18px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.9;
    stroke-linecap: round;
    stroke-linejoin: round;
}}

.metric-card.danger .metric-icon {{
    color: #EF1E32;
    background: rgba(255,238,242,0.62);
}}

.metric-card.success .metric-icon {{
    color: #008C69;
    background: rgba(227,252,246,0.62);
}}

.metric-card.neutral .metric-icon {{
    color: #1768DA;
    background: rgba(234,243,255,0.64);
}}

.metric-label {{
    margin: 0 !important;
    font-size: 0.72rem !important;
    font-weight: 900 !important;
    letter-spacing: 0.075em !important;
}}

.metric-values {{
    margin-top: 8px !important;
    gap: 8px !important;
}}

.metric-current {{
    font-size: 1.55rem !important;
    line-height: 1 !important;
    letter-spacing: -0.025em !important;
    font-weight: 900 !important;
}}

.metric-vs {{
    font-size: 0.72rem !important;
    font-weight: 650 !important;
}}

.metric-delta {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 5px !important;
    width: fit-content !important;
    margin-top: 9px !important;
    padding: 5px 9px !important;
    border-radius: 999px !important;
    font-size: 0.73rem !important;
    font-weight: 850 !important;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}}

.metric-card.danger .metric-delta {{
    background: rgba(255,70,91,0.11) !important;
}}

.metric-card.success .metric-delta {{
    background: rgba(0,173,132,0.11) !important;
}}

.metric-card.neutral .metric-delta {{
    background: rgba(23,104,218,0.09) !important;
}}

.metric-arrow {{
    font-size: 0.95rem;
    line-height: 1;
    font-weight: 900;
}}

.metric-trend {{
    position: absolute !important;
    right: 7px !important;
    bottom: -1px !important;
    width: 45% !important;
    height: 43px !important;
    opacity: 0.72;
    z-index: 1 !important;
    pointer-events: none;
}}

.metric-trend svg {{
    width: 100%;
    height: 100%;
    overflow: visible;
}}

.metric-trend .trend-line {{
    stroke: currentColor;
    stroke-width: 2.1;
    vector-effect: non-scaling-stroke;
}}

.metric-trend .trend-area {{
    opacity: 0.75;
}}

.metric-card.danger .metric-trend {{
    color: #F33B55;
}}

.metric-card.success .metric-trend {{
    color: #22B99B;
}}

.metric-card.neutral .metric-trend {{
    color: #4A91E8;
}}

.metric-card:hover {{
    transform: translateY(-2px) !important;
}}

.performance-panel {{
    min-height: 132px !important;
    border-radius: 18px !important;
    padding: 18px 20px 17px 20px !important;
    position: relative !important;
    overflow: hidden !important;
    backdrop-filter: blur(22px) saturate(140%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(140%) !important;
}}

.performance-panel::after {{
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
    background: linear-gradient(
        125deg,
        rgba(255,255,255,0.30),
        transparent 48%,
        rgba(255,255,255,0.08)
    );
}}

.decline-panel {{
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.70),
        rgba(255,224,231,0.32)
    ) !important;
}}

.positive-panel {{
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.70),
        rgba(207,250,241,0.32)
    ) !important;
}}

.neutral-panel {{
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.70),
        rgba(218,234,255,0.30)
    ) !important;
}}

.panel-label {{
    font-size: 0.72rem !important;
    font-weight: 900 !important;
    letter-spacing: 0.075em !important;
}}

.panel-title {{
    font-size: 0.94rem !important;
    font-weight: 800 !important;
    line-height: 1.45 !important;
}}

/* Dark-mode overrides are intentionally scoped below.
   Do NOT tint cards dark in light mode. */

@media (max-width: 900px) {{
    .metric-card {{
        min-height: 122px !important;
    }}

    .metric-current {{
        font-size: 1.35rem !important;
    }}

    .metric-trend {{
        width: 40% !important;
    }}
}}


.report-table-wrap {{ width:100%; max-width:100%; overflow-x:auto; margin:10px 0 14px; border-radius:10px; }}
.report-table {{ width:max-content; max-width:100%; table-layout:auto; border-collapse:collapse; font-size:0.88rem; background:rgba(8,25,83,0.35); }}
.report-table th, .report-table td {{ padding:6px 9px; text-align:left; vertical-align:top; border:1px solid rgba(160,190,255,0.28); }}
.report-table th {{ font-weight:800; background:rgba(70,110,210,0.28); white-space:normal; min-width:0; }}
.report-table tbody tr:nth-child(even) {{ background:rgba(255,255,255,0.035); }}
.report-table td {{ overflow-wrap:normal; white-space:nowrap; }}
.report-table th:first-child, .report-table td:first-child {{ white-space:normal; }}
</style>
""",
    unsafe_allow_html=True,
)

# Theme-aware compatibility layer for native Streamlit/BaseWeb elements.
# Values are recomputed from the app's own theme toggle on every rerun.
st.markdown(
    f"""
    <style>
    :root {{
      color-scheme: {"dark" if st.session_state.dark_mode else "light"};
      --tp-text: {TEXT};
      --tp-muted: {TEXT_SECONDARY};
      --tp-surface: {CARD_BACKGROUND};
      --tp-input: {INPUT_BACKGROUND};
      --tp-border: {INPUT_BORDER};
    }}

    /* Main text and headings */
    html body [data-testid="stApp"] [data-testid="stMarkdownContainer"],
    html body [data-testid="stApp"] [data-testid="stMarkdownContainer"] p,
    html body [data-testid="stApp"] [data-testid="stMarkdownContainer"] li,
    html body [data-testid="stApp"] [data-testid="stMarkdownContainer"] blockquote,
    html body [data-testid="stApp"] [data-testid="stCaptionContainer"],
    html body [data-testid="stApp"] [data-testid="stWidgetLabel"],
    html body [data-testid="stApp"] [data-testid="stWidgetLabel"] p,
    html body [data-testid="stApp"] label,
    html body [data-testid="stApp"] label p,
    html body [data-testid="stApp"] [data-testid="stMetricLabel"],
    html body [data-testid="stApp"] [data-testid="stMetricLabel"] *,
    html body [data-testid="stApp"] [data-testid="stMetricValue"],
    html body [data-testid="stApp"] [data-testid="stMetricDelta"] {{
      color: var(--tp-text) !important;
    }}

    html body [data-testid="stApp"] [data-testid="stCaptionContainer"],
    html body [data-testid="stApp"] [data-testid="stCaptionContainer"] *,
    html body [data-testid="stApp"] small {{
      color: var(--tp-muted) !important;
    }}

    /* Inputs, select boxes, multiselects, date/time and number fields */
    html body [data-testid="stApp"] input,
    html body [data-testid="stApp"] textarea,
    html body [data-testid="stApp"] [data-baseweb="select"] input,
    html body [data-testid="stApp"] [data-baseweb="select"] [role="combobox"],
    html body [data-testid="stApp"] [data-baseweb="input"] > div,
    html body [data-testid="stApp"] [data-baseweb="textarea"] > div {{
      color: var(--tp-text) !important;
      caret-color: var(--tp-text) !important;
    }}

    html body [data-testid="stApp"] input::placeholder,
    html body [data-testid="stApp"] textarea::placeholder {{
      color: var(--tp-muted) !important;
      opacity: .85 !important;
    }}

    html body [data-testid="stApp"] [data-baseweb="select"] [class*="singleValue"],
    html body [data-testid="stApp"] [data-baseweb="select"] [class*="multiValue"],
    html body [data-testid="stApp"] [data-baseweb="select"] [class*="placeholder"] {{
      color: var(--tp-text) !important;
    }}

    /* Tabs, expanders, popovers and buttons */
    html body [data-testid="stApp"] [role="tab"],
    html body [data-testid="stApp"] [data-testid="stExpander"] summary,
    html body [data-testid="stApp"] [data-testid="stExpander"] summary *,
    html body [data-testid="stApp"] [data-testid="stPopover"] button,
    html body [data-testid="stApp"] [data-testid="stButton"] button {{
      color: var(--tp-text) !important;
    }}

    /* Portaled BaseWeb menus render outside the app root */
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    [role="listbox"],
    [role="menu"] {{
      color: var(--tp-text) !important;
      background-color: {"#10234A" if st.session_state.dark_mode else "#FFFFFF"} !important;
      border-color: var(--tp-border) !important;
    }}
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="menu"] [role="option"],
    [role="listbox"] [role="option"],
    [role="menu"] [role="menuitem"] {{
      color: var(--tp-text) !important;
    }}
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="menu"] [role="option"]:hover,
    [role="listbox"] [role="option"]:hover,
    [role="menu"] [role="menuitem"]:hover {{
      background-color: {"rgba(112,155,245,.22)" if st.session_state.dark_mode else "rgba(35,91,190,.10)"} !important;
    }}

    /* Dataframes and native tables */
    html body [data-testid="stApp"] [data-testid="stDataFrame"],
    html body [data-testid="stApp"] [data-testid="stTable"],
    html body [data-testid="stApp"] table {{
      color: var(--tp-text) !important;
    }}
    html body [data-testid="stApp"] [data-testid="stDataFrame"] *,
    html body [data-testid="stApp"] [data-testid="stTable"] *,
    html body [data-testid="stApp"] table th,
    html body [data-testid="stApp"] table td {{
      color: var(--tp-text) !important;
    }}

    /* Keep SVG icons visible in both palettes without recolouring charts */
    html body [data-testid="stApp"] [data-testid="stWidgetLabel"] svg,
    html body [data-testid="stApp"] [data-testid="stExpander"] svg {{
      color: var(--tp-text) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FINAL PREMIUM KPI CARD VISUAL OVERRIDE
# =========================================================

st.html(
    """
    <style>

    /* -----------------------------------------------------
       PREMIUM GLASS KPI CARDS
       White/translucent surface + strong status hue +
       colored mini area chart inside the lower-right.
    ----------------------------------------------------- */

    .metric-card {
        position: relative !important;
        min-height: 150px !important;
        padding: 18px 20px 17px 20px !important;
        overflow: hidden !important;
        isolation: isolate !important;
        border-radius: 18px !important;
        border: 1.5px solid rgba(255,255,255,0.72) !important;
        background: rgba(255,255,255,0.48) !important;
        backdrop-filter: blur(22px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(145%) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.88),
            inset 0 0 26px rgba(255,255,255,0.22),
            0 12px 30px rgba(21,57,120,0.10) !important;
        transition: transform .18s ease, box-shadow .18s ease !important;
    }

    /* soft colored glass hue inside the card */
    .metric-card::before {
        content: "";
        position: absolute;
        inset: 0;
        border-radius: inherit;
        pointer-events: none;
        z-index: -2;
    }

    .metric-card.danger::before {
        background:
            radial-gradient(circle at 88% 84%, rgba(255,42,82,0.20), transparent 43%),
            linear-gradient(135deg, rgba(255,255,255,0.66), rgba(255,226,234,0.24));
    }

    .metric-card.success::before {
        background:
            radial-gradient(circle at 88% 84%, rgba(0,190,150,0.22), transparent 43%),
            linear-gradient(135deg, rgba(255,255,255,0.66), rgba(213,249,241,0.24));
    }

    .metric-card.neutral::before {
        background:
            radial-gradient(circle at 88% 84%, rgba(55,126,235,0.18), transparent 43%),
            linear-gradient(135deg, rgba(255,255,255,0.66), rgba(220,235,255,0.22));
    }

    /* colored status border */
    .metric-card.danger {
        border-color: #ff3650 !important;
        box-shadow:
            inset 0 0 0 1px rgba(255,54,80,0.16),
            inset 0 0 25px rgba(255,54,80,0.045),
            inset 0 1px 0 rgba(255,255,255,0.88),
            0 12px 30px rgba(255,54,80,0.10) !important;
    }

    .metric-card.success {
        border-color: #00a77a !important;
        box-shadow:
            inset 0 0 0 1px rgba(0,167,122,0.16),
            inset 0 0 25px rgba(0,167,122,0.045),
            inset 0 1px 0 rgba(255,255,255,0.88),
            0 12px 30px rgba(0,167,122,0.10) !important;
    }

    .metric-card.neutral {
        border-color: #2f79d8 !important;
    }

    .metric-card:hover {
        transform: translateY(-2px) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.92),
            0 16px 36px rgba(21,57,120,0.14) !important;
    }

    /* keep actual content above the chart */
    .metric-topline,
    .metric-values,
    .metric-delta {
        position: relative !important;
        z-index: 4 !important;
    }

    .metric-topline {
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
        margin-bottom: 10px !important;
    }

    .metric-icon {
        width: 43px !important;
        height: 43px !important;
        min-width: 43px !important;
        border-radius: 50% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: rgba(255,255,255,0.42) !important;
        border: 1px solid rgba(255,255,255,0.78) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.88),
            0 4px 12px rgba(20,50,100,0.08) !important;
    }

    .metric-icon svg {
        width: 21px !important;
        height: 21px !important;
        fill: none !important;
        stroke-width: 1.9 !important;
    }

    .metric-card.danger .metric-icon,
    .metric-card.danger .metric-icon svg {
        color: #e31c2b !important;
        stroke: #e31c2b !important;
    }

    .metric-card.success .metric-icon,
    .metric-card.success .metric-icon svg {
        color: #008d68 !important;
        stroke: #008d68 !important;
    }

    .metric-card.neutral .metric-icon,
    .metric-card.neutral .metric-icon svg {
        color: #1768da !important;
        stroke: #1768da !important;
    }

    .metric-label {
        font-size: .72rem !important;
        font-weight: 900 !important;
        letter-spacing: .075em !important;
    }

    .metric-card.danger .metric-label { color: #e31c2b !important; }
    .metric-card.success .metric-label { color: #008d68 !important; }
    .metric-card.neutral .metric-label { color: #1768da !important; }

    .metric-values {
        display: flex !important;
        align-items: baseline !important;
        gap: 7px !important;
        white-space: nowrap !important;
    }

    .metric-current {
        font-size: 1.48rem !important;
        font-weight: 900 !important;
        letter-spacing: -.025em !important;
        color: #092b68 !important;
    }

    .metric-vs {
        font-size: .69rem !important;
        font-weight: 700 !important;
        color: #46638f !important;
    }

    .metric-delta {
        display: inline-flex !important;
        align-items: center !important;
        gap: 6px !important;
        margin-top: 10px !important;
        padding: 7px 11px !important;
        border-radius: 999px !important;
        font-size: .72rem !important;
        font-weight: 850 !important;
        width: fit-content !important;
    }

    .metric-delta.danger {
        color: #e31c2b !important;
        background: rgba(255,40,65,0.10) !important;
    }

    .metric-delta.success {
        color: #008d68 !important;
        background: rgba(0,167,122,0.10) !important;
    }

    .metric-delta.neutral {
        color: #1768da !important;
        background: rgba(23,104,218,0.09) !important;
    }

    .metric-arrow {
        font-size: .9rem !important;
        font-weight: 950 !important;
    }

    /* -----------------------------------------------------
       MINI AREA CHART — the visual element from your sample
    ----------------------------------------------------- */

    .metric-chart {
        position: absolute !important;
        right: -1px !important;
        bottom: -1px !important;
        width: 55% !important;
        height: 68px !important;
        z-index: 2 !important;
        pointer-events: none !important;
        opacity: .90 !important;
        mask-image: linear-gradient(to right, transparent 0%, black 22%, black 100%);
        -webkit-mask-image: linear-gradient(to right, transparent 0%, black 22%, black 100%);
    }

    .metric-chart svg {
        width: 100% !important;
        height: 100% !important;
        overflow: visible !important;
    }

    .metric-chart .chart-line {
        fill: none !important;
        stroke-width: 2.4 !important;
        vector-effect: non-scaling-stroke !important;
        filter: drop-shadow(0 1px 3px rgba(0,0,0,.08));
    }

    .metric-chart .chart-area {
        opacity: .82 !important;
    }

    .metric-card.danger .metric-chart { color: #ff4262 !important; }
    .metric-card.success .metric-chart { color: #18b99a !important; }
    .metric-card.neutral .metric-chart { color: #3e8be7 !important; }

    .metric-card.danger .metric-chart .chart-line { stroke: #ff4262 !important; }
    .metric-card.success .metric-chart .chart-line { stroke: #18b99a !important; }
    .metric-card.neutral .metric-chart .chart-line { stroke: #3e8be7 !important; }

    /* dark mode: same structure, darker glass */
    body:has([data-testid="stAppViewContainer"] .dark-theme) .metric-card,
    .dark-theme .metric-card {
        background: rgba(8,22,55,0.52) !important;
        border-color: rgba(255,255,255,0.22) !important;
    }

    @media (max-width: 900px) {
        .metric-card { min-height: 145px !important; }
        .metric-current { font-size: 1.32rem !important; }
        .metric-chart { width: 50% !important; height: 58px !important; }
    }

    </style>
    """
)

# =========================================================
# SECTION PERFORMANCE VERDICTS
# =========================================================

def add_section_performance_statuses(report_text, statuses):
    """Insert a compact status line after each matching report heading."""
    if not report_text or not statuses:
        return report_text

    aliases = {
        "Plan vs Actual": ["planned versus actual", "plan vs actual", "planned vs actual"],
        "Volume and commercial outcomes": ["3.1 volume and commercial outcomes", "volume and commercial outcomes"],
        "Conversion and acquisition efficiency": ["3.2 conversion and acquisition efficiency", "conversion and acquisition efficiency"],
        "Source-wise root-cause analysis": ["source-wise root-cause analysis", "source-wise root cause analysis"],
        "Advisor-tenure mix": ["advisor tenure mix", "advisor-tenure mix"],
    }
    emoji = {"GOOD": "🟢", "BAD": "🔴", "MIXED": "🟠"}
    lines = report_text.splitlines()
    output = []
    inserted = set()
    for line in lines:
        output.append(line)
        heading = re.sub(r"^#{1,6}\s*", "", line).strip().lower()
        if not line.lstrip().startswith("#"):
            continue
        for label, variants in aliases.items():
            if label in inserted or label not in statuses:
                continue
            if any(v in heading for v in variants):
                item = statuses[label]
                status = str(item.get("status", "MIXED")).upper()
                if status not in emoji:
                    status = "MIXED"
                reason = str(item.get("reason", "")).strip()
                output.append("")
                output.append(f"**Performance Status: {emoji[status]} {status}**")
                if reason:
                    output.append(f"*Assessment basis: {reason}*")
                inserted.add(label)
                break
    return "\n".join(output)


# =========================================================
# HTML RENDER HELPER
# =========================================================

def render_html(content):
    st.html(
        textwrap.dedent(
            str(content)
        ).strip()
    )


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def clean_unique_values(values):

    result = []

    for value in values:

        if pd.isna(value):
            continue

        value = str(value).strip()

        if value:
            result.append(value)

    return sorted(set(result))


def _num(value, default=0.0):

    try:

        if pd.isna(value):
            return default

        return float(value)

    except Exception:

        return default


def _fmt_number(value):

    return f"{_num(value):,.0f}"


def _fmt_currency(value):

    return f"₹{_num(value):,.0f}"


def _fmt_pct(value):

    return f"{_num(value):+.1f}%"


def _movement(current, previous):

    current = _num(current)
    previous = _num(previous)

    difference = current - previous

    if previous == 0:

        pct = None

    else:

        pct = (
            difference
            / abs(previous)
            * 100
        )

    return difference, pct


def _performance_status(
    current,
    previous,
    higher_is_better=True,
):

    current = _num(current)
    previous = _num(previous)

    if current == previous:
        return "neutral"

    if higher_is_better:

        return (
            "improved"
            if current > previous
            else "deteriorated"
        )

    return (
        "improved"
        if current < previous
        else "deteriorated"
    )


# =========================================================
# CHECK TOOL PERFORMANCE
# =========================================================

def get_check_tool_performance(
    check_df,
    program_code,
):

    if check_df is None:
        return None

    if check_df.empty:
        return None

    if "program_code" not in check_df.columns:
        return None

    mask = (
        check_df["program_code"]
        .astype(str)
        .str.strip()
        .eq(
            str(program_code).strip()
        )
    )

    rows = check_df.loc[mask].copy()

    if rows.empty:
        return None


    def sum_column(column):

        if column not in rows.columns:
            return 0.0

        values = pd.to_numeric(
            rows[column],
            errors="coerce",
        )

        return values.sum(
            min_count=1
        )


    current_leads = sum_column("leads")
    current_applications = sum_column("applications")
    current_enrollments = sum_column("enrollments")
    current_spend = sum_column("spends")
    current_warm_leads = sum_column("warm_leads")

    previous_leads = sum_column(
        "previous_batch_leads"
    )

    previous_applications = sum_column(
        "previous_batch_applications"
    )

    previous_enrollments = sum_column(
        "previous_batch_enrollments"
    )

    previous_spend = sum_column(
        "previous_batch_spends"
    )

    previous_warm_leads = sum_column(
        "previous_batch_warm_leads"
    )


    current_cpl = (
        current_spend / current_leads
        if current_leads
        else 0
    )

    previous_cpl = (
        previous_spend / previous_leads
        if previous_leads
        else 0
    )


    current_cac = (
        current_spend / current_enrollments
        if current_enrollments
        else 0
    )

    previous_cac = (
        previous_spend / previous_enrollments
        if previous_enrollments
        else 0
    )


    current_lead_to_application = (
        current_applications
        / current_leads
        * 100
        if current_leads
        else 0
    )

    previous_lead_to_application = (
        previous_applications
        / previous_leads
        * 100
        if previous_leads
        else 0
    )


    current_application_to_enrollment = (
        current_enrollments
        / current_applications
        * 100
        if current_applications
        else 0
    )

    previous_application_to_enrollment = (
        previous_enrollments
        / previous_applications
        * 100
        if previous_applications
        else 0
    )


    current_lead_to_enrollment = (
        current_enrollments
        / current_leads
        * 100
        if current_leads
        else 0
    )

    previous_lead_to_enrollment = (
        previous_enrollments
        / previous_leads
        * 100
        if previous_leads
        else 0
    )


    return {

        "current": {

            "spend": current_spend,
            "leads": current_leads,
            "applications": current_applications,
            "enrollments": current_enrollments,
            "warm_leads": current_warm_leads,

            "cpl": current_cpl,
            "cac": current_cac,

            "lead_to_application":
                current_lead_to_application,

            "application_to_enrollment":
                current_application_to_enrollment,

            "lead_to_enrollment":
                current_lead_to_enrollment,
        },

        "previous": {

            "spend": previous_spend,
            "leads": previous_leads,
            "applications": previous_applications,
            "enrollments": previous_enrollments,
            "warm_leads": previous_warm_leads,

            "cpl": previous_cpl,
            "cac": previous_cac,

            "lead_to_application":
                previous_lead_to_application,

            "application_to_enrollment":
                previous_application_to_enrollment,

            "lead_to_enrollment":
                previous_lead_to_enrollment,
        },
    }


# =========================================================
# METRIC CARD
# =========================================================

def render_metric_card(
    title,
    current,
    previous,
    formatter,
    higher_is_better=True,
):

    difference, pct = _movement(
        current,
        previous,
    )

    status = _performance_status(
        current,
        previous,
        higher_is_better,
    )

    if status == "deteriorated":

        card_class = "metric-card danger"
        delta_class = "metric-delta danger"

    elif status == "improved":

        card_class = "metric-card success"
        delta_class = "metric-delta success"

    else:

        card_class = "metric-card neutral"
        delta_class = "metric-delta neutral"


    if pct is None:

        delta_text = f"{difference:+,.0f}"

    else:

        delta_text = (
            f"{difference:+,.0f}"
            f" ({pct:+.1f}%)"
        )


    icon_map = {
        "SPEND": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="3.5" y="5.5" width="17" height="13" rx="2.5"></rect>
                <path d="M3.5 9.5h17"></path>
                <path d="M16 14h2.5"></path>
            </svg>
        """,
        "LEADS": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="12" cy="8" r="3.2"></circle>
                <path d="M5.5 19c.6-3.1 3-4.9 6.5-4.9s5.9 1.8 6.5 4.9"></path>
                <path d="M5.5 10.5a2.6 2.6 0 0 0-2 2.5"></path>
                <path d="M18.5 10.5a2.6 2.6 0 0 1 2 2.5"></path>
            </svg>
        """,
        "APPLICATIONS": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M7 3.5h7l4 4V20.5H7z"></path>
                <path d="M14 3.5v4h4"></path>
                <path d="M10 11h5"></path>
                <path d="M10 14.5h5"></path>
                <path d="M10 18h3.5"></path>
            </svg>
        """,
        "ENROLLMENTS": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M3.5 7.5 12 4l8.5 3.5L12 11z"></path>
                <path d="M6 9.5v5.5c2.5 2.1 9.5 2.1 12 0V9.5"></path>
                <path d="M20.5 8v6"></path>
            </svg>
        """,
        "CPL": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="10" cy="10" r="5.5"></circle>
                <path d="M14 14l6 6"></path>
                <path d="M8 10h4"></path>
                <path d="M10 8v4"></path>
            </svg>
        """,
        "CAC": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M4 19.5V12"></path>
                <path d="M10 19.5V8"></path>
                <path d="M16 19.5V4.5"></path>
                <path d="M3 19.5h18"></path>
                <path d="m17 7 2-2 2 2"></path>
            </svg>
        """,
    }

    icon_svg = icon_map.get(
        str(title).upper(),
        """
        <svg viewBox="0 0 24 24" aria-hidden="true">
            <circle cx="12" cy="12" r="8"></circle>
        </svg>
        """,
    )

    safe_id = re.sub(r"[^A-Za-z0-9_]", "_", str(title))

    render_html(
        f"""
        <div class="{card_class}">

            <div class="metric-topline">

                <div class="metric-icon">
                    {icon_svg}
                </div>

                <div class="metric-label">
                    {html.escape(str(title))}
                </div>

            </div>

            <div class="metric-values">

                <span class="metric-current">
                    {html.escape(str(formatter(current)))}
                </span>

                <span class="metric-vs">
                    vs {html.escape(str(formatter(previous)))}
                </span>

            </div>

            <div class="{delta_class}">
                <span class="metric-arrow">
                    {"↑" if difference >= 0 else "↓"}
                </span>
                {html.escape(delta_text)}
            </div>

            <div class="metric-chart" aria-hidden="true">
                <svg viewBox="0 0 150 46" preserveAspectRatio="none">
                    <defs>
                        <linearGradient id="trendFill_{safe_id}" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stop-color="currentColor" stop-opacity="0.22"></stop>
                            <stop offset="100%" stop-color="currentColor" stop-opacity="0"></stop>
                        </linearGradient>
                    </defs>
                    <path class="chart-area"
                        d="M0,42 C18,41 20,36 35,37 C49,38 54,27 68,29 C82,31 85,18 99,20 C111,22 118,9 130,13 C138,16 142,7 150,4 L150,46 L0,46 Z"
                        fill="url(#trendFill_{safe_id})">
                    </path>
                    <path class="chart-line"
                        d="M0,42 C18,41 20,36 35,37 C49,38 54,27 68,29 C82,31 85,18 99,20 C111,22 118,9 130,13 C138,16 142,7 150,4"
                        fill="none">
                    </path>
                </svg>
            </div>

        </div>
        """
    )


# =========================================================
# DETERMINISTIC PERFORMANCE REPORT
# =========================================================

def render_performance_report(
    performance,
    program_code,
    old_batch_code,
):

    if not performance:
        return


    current = performance["current"]
    previous = performance["previous"]


    render_html(
        f"""
        <div class="comparison-header">

            <div class="comparison-title">

                {html.escape(str(program_code))}

                <span>
                    • Current vs Old Batch
                </span>

            </div>

            <div class="comparison-subtitle">

                New Batch:
                <b>{html.escape(str(program_code))}</b>

                &nbsp;•&nbsp;

                Old Batch:
                <b>
                    {
                        html.escape(str(old_batch_code))
                        if old_batch_code
                        else "Unavailable"
                    }
                </b>

            </div>

        </div>
        """
    )


    row1 = st.columns(
        4,
        gap="small",
    )


    with row1[0]:

        render_metric_card(
            "SPEND",
            current["spend"],
            previous["spend"],
            _fmt_currency,
            True,
        )


    with row1[1]:

        render_metric_card(
            "LEADS",
            current["leads"],
            previous["leads"],
            _fmt_number,
            True,
        )


    with row1[2]:

        render_metric_card(
            "APPLICATIONS",
            current["applications"],
            previous["applications"],
            _fmt_number,
            True,
        )


    with row1[3]:

        render_metric_card(
            "ENROLLMENTS",
            current["enrollments"],
            previous["enrollments"],
            _fmt_number,
            True,
        )


    row2 = st.columns(
        [1, 1, 2],
        gap="small",
    )


    with row2[0]:

        render_metric_card(
            "CPL",
            current["cpl"],
            previous["cpl"],
            _fmt_currency,
            False,
        )


    with row2[1]:

        render_metric_card(
            "CAC",
            current["cac"],
            previous["cac"],
            _fmt_currency,
            False,
        )


    # -----------------------------------------------------
    # IDENTIFY MOVEMENTS
    # -----------------------------------------------------

    deteriorations = []
    improvements = []


    metrics = [

        (
            "CAC",
            current["cac"],
            previous["cac"],
            False,
        ),

        (
            "CPL",
            current["cpl"],
            previous["cpl"],
            False,
        ),

        (
            "Leads",
            current["leads"],
            previous["leads"],
            True,
        ),

        (
            "Applications",
            current["applications"],
            previous["applications"],
            True,
        ),

        (
            "Enrollments",
            current["enrollments"],
            previous["enrollments"],
            True,
        ),

        (
            "Lead → Application",
            current["lead_to_application"],
            previous["lead_to_application"],
            True,
        ),

        (
            "Application → Enrollment",
            current["application_to_enrollment"],
            previous["application_to_enrollment"],
            True,
        ),

        (
            "Lead → Enrollment",
            current["lead_to_enrollment"],
            previous["lead_to_enrollment"],
            True,
        ),
    ]


    for (
        name,
        current_value,
        previous_value,
        higher_is_better,
    ) in metrics:

        difference, pct = _movement(
            current_value,
            previous_value,
        )

        status = _performance_status(
            current_value,
            previous_value,
            higher_is_better,
        )

        item = {
            "name": name,
            "current": current_value,
            "previous": previous_value,
            "difference": difference,
            "pct": pct,
        }


        if status == "deteriorated":

            deteriorations.append(item)

        elif status == "improved":

            improvements.append(item)


    deteriorations.sort(
        key=lambda x:
        abs(x["pct"])
        if x["pct"] is not None
        else 0,
        reverse=True,
    )

    improvements.sort(
        key=lambda x:
        abs(x["pct"])
        if x["pct"] is not None
        else 0,
        reverse=True,
    )


    decline_col, positive_col = st.columns(
        [1.25, 0.85],
        gap="small",
    )


    # -----------------------------------------------------
    # PERFORMANCE DECLINED
    # -----------------------------------------------------

    with decline_col:

        if deteriorations:

            primary = deteriorations[0]

            pct = (
                primary["pct"]
                if primary["pct"] is not None
                else 0
            )


            cac_pct = (
                (
                    current["cac"]
                    - previous["cac"]
                )
                / previous["cac"]
                * 100
                if previous["cac"]
                else 0
            )

            cpl_pct = (
                (
                    current["cpl"]
                    - previous["cpl"]
                )
                / previous["cpl"]
                * 100
                if previous["cpl"]
                else 0
            )


            render_html(
                f"""
                <div class="performance-panel decline-panel">

                    <div class="panel-label decline-label">
                        PERFORMANCE DECLINED
                    </div>

                    <div class="panel-title">

                        {html.escape(str(primary["name"]))}
                        deteriorated by
                        {primary["difference"]:+,.0f}
                        ({pct:+.1f}%)
                        compared with
                        {html.escape(str(old_batch_code))}.

                    </div>

                    <div class="panel-point">
                        • CAC:
                        {current["cac"] - previous["cac"]:+,.0f}
                        ({cac_pct:+.1f}%)
                    </div>

                    <div class="panel-point">
                        • CPL:
                        {current["cpl"] - previous["cpl"]:+,.0f}
                        ({cpl_pct:+.1f}%)
                    </div>

                    <div class="panel-point">
                        • Lead → Enrollment:
                        {
                            current["lead_to_enrollment"]
                            - previous["lead_to_enrollment"]
                        :+.2f}
                        pp
                    </div>

                </div>
                """
            )

        else:

            render_html(
                """
                <div class="performance-panel neutral-panel">

                    <div class="panel-label">
                        PERFORMANCE
                    </div>

                    <div class="panel-title">
                        No material deterioration detected.
                    </div>

                </div>
                """
            )


    # -----------------------------------------------------
    # POSITIVE MOVEMENT
    # -----------------------------------------------------

    with positive_col:

        if improvements:

            primary = improvements[0]

            if "→" in primary["name"]:

                title = (
                    f"{primary['name']} improved by "
                    f"{primary['difference']:+.2f} pp"
                )

            else:

                pct = (
                    primary["pct"]
                    if primary["pct"] is not None
                    else 0
                )

                title = (
                    f"{primary['name']} improved by "
                    f"{primary['difference']:+,.0f}"
                    f" ({pct:+.1f}%)"
                )


            render_html(
                f"""
                <div class="performance-panel positive-panel">

                    <div class="panel-label positive-label">
                        POSITIVE MOVEMENT
                    </div>

                    <div class="panel-title">
                        {html.escape(title)}
                    </div>

                </div>
                """
            )

        else:

            render_html(
                """
                <div class="performance-panel neutral-panel">

                    <div class="panel-label">
                        POSITIVE MOVEMENT
                    </div>

                    <div class="panel-title">
                        No material positive movement detected.
                    </div>

                </div>
                """
            )


# =========================================================
# BUILD DETERMINISTIC CONTEXT FOR LLM
# =========================================================

def build_ai_analysis_context(
    performance,
    program_code,
    old_batch_code,
):

    if not performance:
        return ""

    c = performance["current"]
    p = performance["previous"]


    def comparison(
        name,
        current,
        previous,
        lower_is_better=False,
    ):

        difference, pct = _movement(
            current,
            previous,
        )

        if lower_is_better:

            status = (
                "IMPROVED"
                if difference < 0
                else
                "DETERIORATED"
                if difference > 0
                else
                "UNCHANGED"
            )

        else:

            status = (
                "IMPROVED"
                if difference > 0
                else
                "DETERIORATED"
                if difference < 0
                else
                "UNCHANGED"
            )

        return (
            f"{name}: "
            f"current={current:.2f}, "
            f"previous={previous:.2f}, "
            f"change={difference:+.2f}, "
            f"change_pct="
            f"{pct:+.2f}% "
            f"status={status}"
        )


    context = f"""
DETERMINISTIC BUSINESS PERFORMANCE CONTEXT

Program:
{program_code}

Current/New Batch:
{program_code}

Previous/Old Batch:
{old_batch_code or "Unavailable"}

IMPORTANT:
All numbers below are deterministic calculations.
Use these numbers directly.
Do not invent replacement values.
Do not average source-level CAC/CPL.
Do not claim causality unless the available evidence supports it.

VOLUME
{comparison("Leads", c["leads"], p["leads"])}

{comparison("Applications", c["applications"], p["applications"])}

{comparison("Enrollments", c["enrollments"], p["enrollments"])}

{comparison("Warm Leads", c["warm_leads"], p["warm_leads"])}

COST / EFFICIENCY
{comparison("Spend", c["spend"], p["spend"])}

{comparison("CPL", c["cpl"], p["cpl"], lower_is_better=True)}

{comparison("CAC", c["cac"], p["cac"], lower_is_better=True)}

FUNNEL CONVERSION
Current Lead → Application:
{c["lead_to_application"]:.2f}%

Previous Lead → Application:
{p["lead_to_application"]:.2f}%

Change:
{c["lead_to_application"] - p["lead_to_application"]:+.2f} pp

Current Application → Enrollment:
{c["application_to_enrollment"]:.2f}%

Previous Application → Enrollment:
{p["application_to_enrollment"]:.2f}%

Change:
{c["application_to_enrollment"] - p["application_to_enrollment"]:+.2f} pp

Current Lead → Enrollment:
{c["lead_to_enrollment"]:.2f}%

Previous Lead → Enrollment:
{p["lead_to_enrollment"]:.2f}%

Change:
{c["lead_to_enrollment"] - p["lead_to_enrollment"]:+.2f} pp
""".strip()

    return context


# =========================================================
# AI DIAGNOSIS PROMPT
# =========================================================

def build_ai_prompt(
    performance,
    program_code,
    old_batch_code,
):

    context = build_ai_analysis_context(
        performance,
        program_code,
        old_batch_code,
    )


    return f"""
You are a Senior Business Performance Analyst supporting Finance,
Marketing and management.

The objective is NOT to produce a generic summary.

Your job is to explain:
1. What changed?
2. How large is the change?
3. Where exactly did performance deteriorate?
4. Which funnel stage is responsible?
5. Is the issue primarily volume, conversion, CPL, CAC, or a combination?
6. What are the strongest positive signals?
7. What are the most important red flags?
8. What should Finance investigate?
9. What should Marketing investigate?
10. What actions could materially improve performance?

Use the deterministic data below.

{context}

STRICT ANALYSIS RULES:

- Use exact numbers from the deterministic context.
- Always compare Current/New Batch against Old Batch.
- Include absolute movement AND percentage movement wherever meaningful.
- For funnel conversion, use percentage-point movement.
- For CPL and CAC, lower is better.
- For leads, applications and enrollments, higher is better.
- Do not say performance improved simply because spend decreased.
- Distinguish lower spend from better efficiency.
- Do not invent source-level causality.
- Do not invent missing data.
- If source-level evidence is unavailable, explicitly say that source-level attribution needs investigation.
- Separate facts from hypotheses.
- Do not write a long narrative.
- Be analytical and management-oriented.
- Prioritize the 3-5 most important findings.
- Avoid repeating the KPI cards word-for-word.
- Explain the relationship between metrics.

IMPORTANT BUSINESS LOGIC:

If leads fall while spend also falls:
explain whether the fall in leads is proportionate to the spend reduction,
and use CPL to determine whether acquisition efficiency actually deteriorated.

If enrollments fall materially faster than leads:
investigate downstream conversion deterioration.

If CAC rises substantially:
identify whether the likely mathematical driver is lower enrollment volume,
higher spend, weaker funnel conversion, or a combination.

If CPL is stable but CAC increases:
highlight downstream conversion as the likely mathematical pressure point.

If CPL increases:
highlight acquisition efficiency deterioration.

If applications decline more than leads:
highlight Lead → Application conversion.

If enrollments decline more than applications:
highlight Application → Enrollment conversion.

Do NOT claim that a marketing channel, campaign, creative, audience,
sales team, or Finance process caused the change unless the supplied
data actually demonstrates it.

Return the analysis using EXACTLY these sections:

## Executive Read

Give 2-3 concise sentences explaining the overall business situation,
with numbers.

## Key Comparisons

Give 4-6 bullets containing the most decision-relevant comparisons.
Each bullet should contain numbers.

## Where Performance Deteriorated

Give 3-5 bullets identifying the largest negative movements.

Explain what each movement means for the business.

## Funnel Diagnosis

Explain:
- Lead → Application
- Application → Enrollment
- Lead → Enrollment

Identify the stage creating the biggest pressure.

Use percentage-point changes.

## Positive Signals

Give 2-4 bullets showing what is working or improving.

Do not force positives if there are none.

## Red Flags

Give 3-5 concise red flags.

Prioritize issues that could materially affect CAC, enrollment volume,
budget efficiency or future batch performance.

## Likely Drivers

Give 3-5 evidence-based drivers.

Clearly label anything that is a hypothesis rather than a proven fact.

Use wording such as:
"Evidence indicates..."
"Mathematically, this is driven by..."
"Hypothesis to investigate..."

## Finance Actions

Give 3-4 concrete actions Finance should investigate.

Examples:
- spend allocation
- budget pacing
- CAC efficiency
- cost concentration
- variance validation
- paid vs non-paid contribution

Only recommend things relevant to the available evidence.

## Marketing Actions

Give 3-4 concrete actions Marketing should investigate.

Examples:
- lead quality
- acquisition efficiency
- funnel conversion
- source mix
- campaign/channel performance

Do not invent channel problems without evidence.

## Priority Actions

End with the TOP 3 actions management should take first.

Format them as:

1. ACTION — WHY IT MATTERS
2. ACTION — WHY IT MATTERS
3. ACTION — WHY IT MATTERS

Keep the entire analysis concise enough for a management dashboard.
""".strip()


# =========================================================
# SAFE AI MARKDOWN → HTML
# =========================================================

def markdown_to_html(content):
    """Render report Markdown, including real HTML tables for Markdown tables."""
    if content is None:
        return ""

    lines = str(content).splitlines()
    output = []
    in_list = False
    in_table = False

    def inline_format(value):
        # Normalize any raw colored span emitted by the model BEFORE escaping.
        # Otherwise the browser displays literal <span ...> text in table cells.
        # Decode escaped HTML in cached/LLM reports before processing it.
        raw = html.unescape(str(value))

        def normalize_colored_span(match):
            attrs = match.group(1) or ""
            inner = re.sub(r"<[^>]+>", "", match.group(2) or "")
            # The requested convention is sign-based: + = green/up, - = red/down.
            sign_match = re.search(r"[+−-]\s*\d", inner)
            if sign_match:
                sign = sign_match.group(0).lstrip().replace("−", "-")[0]
                token = "[[UP]]" if sign == "+" else "[[DOWN]]"
                inner = re.sub(r"[↑↓↗↘]", "", inner, count=1).strip()
                return f"{token} {inner}"
            arrow_match = re.search(r"[↑↓↗↘]", inner)
            if arrow_match:
                arrow = arrow_match.group(0)
                token = "[[UP]]" if arrow in ("↑", "↗") else "[[DOWN]]"
                inner = inner.replace(arrow, "", 1).strip()
                return f"{token} {inner}"
            return inner

        raw = re.sub(
            r"<\s*span\b([^>]*)>(.*?)<\s*/\s*span\s*>",
            normalize_colored_span,
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # Normalize existing plain arrows before handling signed percentages.
        # Their color follows the sign of the change, not the model's color hint.
        def normalize_plain_arrow(match):
            sign = match.group(2).replace("−", "-")
            token = "[[UP]]" if sign == "+" else "[[DOWN]]"
            return f"{token} {sign}"

        raw = re.sub(r"[↑↓↗↘]\s*([+−-])(?=\s*\d+(?:\.\d+)?\s*(?:%|pp)(?![A-Za-z]))", lambda m: ("[[UP]] " if m.group(1) == "+" else "[[DOWN]] ") + m.group(1), raw)

        # Also normalize plain signed percentage changes, including when the
        # model omits HTML entirely. Avoid adding a second arrow if one exists.
        def signed_change(match):
            # A normalized span may already have supplied the arrow token.
            prefix = raw[max(0, match.start() - 12):match.start()]
            if "[[UP]]" in prefix or "[[DOWN]]" in prefix or re.search(r"[↑↓↗↘]\s*$", prefix):
                return match.group(0)
            sign = match.group(1).replace("−", "-")
            token = "[[UP]]" if sign == "+" else "[[DOWN]]"
            return f"{token} {match.group(0)}"

        raw = re.sub(r"(?<![\w\]↑↓↗↘])([+−-])(?=\s*\d+(?:\.\d+)?\s*(?:%|pp)(?![A-Za-z]))", signed_change, raw)
        safe = html.escape(raw, quote=True)
        safe = safe.replace("[[UP]]", "<span style=\"color:#22c55e;font-weight:800;\">↑</span>")
        safe = safe.replace("[[DOWN]]", "<span style=\"color:#ef4444;font-weight:800;\">↓</span>")
        safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
        safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
        safe = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", safe)
        return safe

    def close_list():
        nonlocal in_list
        if in_list:
            output.append("</ul>")
            in_list = False

    def close_table():
        nonlocal in_table
        if in_table:
            output.append("</tbody></table></div>")
            in_table = False

    def is_table_row(value):
        value = value.strip()
        return value.startswith("|") and value.endswith("|") and value.count("|") >= 2

    def cells(value):
        return [cell.strip() for cell in value.strip().strip("|").split("|")]

    for raw in lines:
        line = raw.strip()
        if not line:
            close_list()
            close_table()
            continue

        # Markdown table row; separator row is consumed and not displayed.
        if is_table_row(line):
            close_list()
            row_cells = cells(line)
            if all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in row_cells):
                continue
            if not in_table:
                output.append("<div class='report-table-wrap'><table class='report-table'><thead><tr>")
                output.extend(f"<th>{inline_format(cell)}</th>" for cell in row_cells)
                output.append("</tr></thead><tbody>")
                in_table = True
            else:
                output.append("<tr>")
                output.extend(f"<td>{inline_format(cell)}</td>" for cell in row_cells)
                output.append("</tr>")
            continue
        close_table()

        if re.match(r"^[-•]\s+", line):
            if not in_list:
                output.append("<ul>")
                in_list = True
            item = re.sub(r"^[-•]\s+", "", line)
            output.append(f"<li>{inline_format(item)}</li>")
            continue

        close_list()
        if re.match(r"^\d+\.\s+", line):
            item = re.sub(r"^\d+\.\s+", "", line)
            output.append(f"<div style='margin-bottom:7px;'>{inline_format(item)}</div>")
        else:
            output.append(f"<div style='margin-bottom:7px;'>{inline_format(line)}</div>")

    close_list()
    close_table()
    return "\n".join(output)


# =========================================================
# POST-GENERATION PLAN VS ACTUAL SOURCE FILTER
# =========================================================
def render_plan_vs_actual_output():
    """Render the Plan vs Actual table with its own post-generation source selector."""
    selected_code = st.session_state.get("plan_actual_program_code")
    if not selected_code:
        return
    source_choice = st.session_state.get("plan_actual_output_source_filter", "All")
    old_batches = st.session_state.get("plan_actual_old_batches", [])
    result = build_overall_program_analysis(
        raw_df=raw_df,
        program_code=str(selected_code),
        selected_old_batches=old_batches,
        plan_vs_actual_source_filter=source_choice,
    )
    if result.get("error"):
        st.warning(result["error"])
        return
    metrics = result["batches"][0].get("plan_vs_actual_metrics", {})
    def _fmt_count(value):
        return "N/A" if value is None else f"{value:,.0f}"
    def _fmt_money(value):
        return "N/A" if value is None else f"₹{value:,.0f}"
    def _fmt_pct(value):
        return "N/A" if value is None else f"{value * 100:,.2f}%"
    rows = [
        ("Leads", _fmt_count(metrics.get("planned_leads")), _fmt_count(metrics.get("leads")), metrics.get("lead_plan_attainment_pct")),
        ("Applications", _fmt_count(metrics.get("planned_applications")), _fmt_count(metrics.get("applications")), metrics.get("application_plan_attainment_pct")),
        ("Enrollments", _fmt_count(metrics.get("planned_enrollments")), _fmt_count(metrics.get("enrollments")), metrics.get("enrollment_plan_attainment_pct")),
        ("Spend / budget", _fmt_money(metrics.get("planned_budget")), _fmt_money(metrics.get("spend_observed")), metrics.get("budget_attainment_pct")),
        ("Actual GSV", "N/A", _fmt_money(metrics.get("actual_gsv")), None),
        ("Planned GSV", _fmt_money(metrics.get("planned_gsv")), "N/A", None),
        ("GSV variance", "N/A", _fmt_money(metrics.get("gsv_variance")), None),
        ("GSV attainment", _fmt_money(metrics.get("planned_gsv")), _fmt_money(metrics.get("actual_gsv")), metrics.get("gsv_plan_attainment_pct")),
    ]
    html_rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in (label, planned, actual, ("N/A" if attainment is None else f"{attainment*100:,.2f}%"))) + "</tr>"
        for label, planned, actual, attainment in rows
    )

    # Explain source-plan allocation when the selected source group has no plan rows,
    # or when the selected group contains every plan allocation for this batch.
    batch_rows = raw_df[raw_df["program_code"].astype(str).str.strip().eq(str(selected_code).strip())].copy()
    plan_columns = ["Planned_Budget", "Planned_Lead", "Planned_Application", "Planned_Enrollment", "Planned_GSV"]
    available_plan_columns = [c for c in plan_columns if c in batch_rows.columns]
    all_plan = batch_rows[available_plan_columns].apply(pd.to_numeric, errors="coerce").sum(min_count=1) if available_plan_columns else pd.Series(dtype=float)
    selected_plan_rows = apply_paid_non_paid_filter(batch_rows, source_choice)
    selected_plan = selected_plan_rows[available_plan_columns].apply(pd.to_numeric, errors="coerce").sum(min_count=1) if available_plan_columns else pd.Series(dtype=float)
    if available_plan_columns and selected_plan.isna().all():
        plan_note = "No planned allocations are recorded for this source group; planned values are shown as N/A rather than inferred."
    elif available_plan_columns and source_choice != "All" and all_plan.notna().any() and selected_plan.fillna(0).equals(all_plan.fillna(0)):
        plan_note = "All recorded plan allocations for this batch belong to the selected source group. Therefore, planned totals match All; actual results are filtered to the selected sources."
    else:
        plan_note = "Planned and actual values are both recalculated from the selected source group."

    render_html(f"""
    <div class="ai-section">
      <div class="ai-section-title">2. Plan vs Actual — {html.escape(source_choice)} sources</div>
      <div class="ai-section-body">
        <div class="report-table-wrap">
          <table class="report-table">
            <thead><tr><th>Metric</th><th>Planned</th><th>Actual</th><th>Plan attainment</th></tr></thead>
            <tbody>{html_rows}</tbody>
          </table>
        </div>
        <p style="margin-top:12px">{html.escape(plan_note)} Other generated analysis sections are unchanged.</p>
      </div>
    </div>
    """)


# =========================================================
# PDF EXPORT — GENERATED PROGRAM ANALYSIS
# =========================================================
def build_program_analysis_pdf(analysis_text: str, program_code: str, source_choice: str = "All") -> bytes:
    """Create a downloadable PDF from the already-generated report and live Plan vs Actual selection."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm,
        topMargin=17*mm, bottomMargin=17*mm,
        title=f"Program Performance Analysis - {program_code}",
        author="Program Performance Analysis Agent",
    )

    # DejaVu supports the rupee symbol and common Unicode characters on Streamlit Linux.
    regular_font, bold_font = "Helvetica", "Helvetica-Bold"
    font_candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
    ]
    for regular_path, bold_path in font_candidates:
        if Path(regular_path).exists() and Path(bold_path).exists():
            try:
                pdfmetrics.registerFont(TTFont("ReportSans", regular_path))
                pdfmetrics.registerFont(TTFont("ReportSans-Bold", bold_path))
                regular_font, bold_font = "ReportSans", "ReportSans-Bold"
                break
            except Exception:
                pass

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName=bold_font,
        fontSize=18, leading=23, textColor=colors.HexColor("#15347A"), alignment=TA_LEFT, spaceAfter=5)
    meta_style = ParagraphStyle("ReportMeta", parent=styles["Normal"], fontName=regular_font,
        fontSize=8.5, leading=12, textColor=colors.HexColor("#596579"), spaceAfter=10)
    h_style = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontName=bold_font,
        fontSize=11.5, leading=15, textColor=colors.HexColor("#173B86"), spaceBefore=10, spaceAfter=5, keepWithNext=True)
    body_style = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontName=regular_font,
        fontSize=8.8, leading=13, textColor=colors.HexColor("#202938"), spaceAfter=5)
    bullet_style = ParagraphStyle("ReportBullet", parent=body_style, leftIndent=12, firstLineIndent=-8, spaceAfter=4)
    cell_style = ParagraphStyle("ReportCell", parent=body_style, fontSize=7.5, leading=10, spaceAfter=0)
    header_cell_style = ParagraphStyle("ReportHeaderCell", parent=cell_style, fontName=bold_font, textColor=colors.white)

    story = [Paragraph("Program Performance Analysis Report", title_style),
             Paragraph(f"<b>Program / Batch:</b> {escape(str(program_code))} &nbsp;&nbsp; <b>Plan vs Actual source filter:</b> {escape(str(source_choice))} &nbsp;&nbsp; <b>Generated:</b> {pd.Timestamp.now().strftime('%d %b %Y, %H:%M')}", meta_style)]

    def add_table(rows):
        if not rows:
            return
        cooked=[]
        for ri, row in enumerate(rows):
            cooked.append([Paragraph(escape(str(cell)).replace("\n", "<br/>"), header_cell_style if ri == 0 else cell_style) for cell in row])
        col_count=max(len(r) for r in rows)
        widths=[(A4[0]-32*mm)/col_count]*col_count
        tbl=Table(cooked, colWidths=widths, repeatRows=1, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1D3F8F")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#B9C5D8")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F4FA")]),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        story.extend([tbl, Spacer(1, 5)])

    # Parse the existing generated Markdown without calling the LLM again.
    lines = str(analysis_text or "").replace("```markdown", "").replace("```md", "").replace("```", "").splitlines()
    table_rows=[]
    def flush_table():
        nonlocal table_rows
        if table_rows:
            # Markdown separator rows contain only dashes/colons and are not data.
            cleaned=[r for r in table_rows if not all(re.fullmatch(r"\s*:?-{2,}:?\s*", c or "") for c in r)]
            add_table(cleaned)
            table_rows=[]
    skipping_plan_section = False
    for raw_line in lines:
        line=raw_line.strip()
        if re.match(r"^#{1,6}\s+", line):
            heading_text = re.sub(r"^#{1,6}\s+", "", line).strip()
            skipping_plan_section = bool(re.search(r"plan\s*vs\s*actual|planned\s+versus\s+actual", heading_text, re.I))
            if skipping_plan_section:
                flush_table()
                continue
        elif skipping_plan_section:
            continue
        if not line:
            flush_table(); story.append(Spacer(1, 2)); continue
        if line.startswith("|") and line.endswith("|"):
            cells=[c.strip() for c in line.strip("|").split("|")]
            table_rows.append(cells); continue
        flush_table()
        heading=re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            story.append(Paragraph(escape(heading.group(2)), h_style)); continue
        bullet=re.match(r"^[-*•]\s+(.*)$", line)
        numbered=re.match(r"^(\d+[.)])\s+(.*)$", line)
        content=bullet.group(1) if bullet else (f"{numbered.group(1)} {numbered.group(2)}" if numbered else line)
        content=escape(content)
        content=re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", content)
        content=re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", content)
        if bullet:
            story.append(Paragraph("• " + content, bullet_style))
        else:
            story.append(Paragraph(content, body_style))
    flush_table()

    # Add the interactive Plan vs Actual values exactly as currently selected in the UI.
    selected_code = st.session_state.get("plan_actual_program_code") or program_code
    old_batches = st.session_state.get("plan_actual_old_batches", [])
    try:
        result = build_overall_program_analysis(
            raw_df=raw_df, program_code=str(selected_code), selected_old_batches=old_batches,
            plan_vs_actual_source_filter=source_choice,
        )
        if not result.get("error") and result.get("batches"):
            metrics=result["batches"][0].get("plan_vs_actual_metrics", {})
            def fmt_count(v): return "N/A" if v is None else f"{v:,.0f}"
            def fmt_money(v): return "N/A" if v is None else f"₹{v:,.0f}"
            def fmt_pct(v): return "N/A" if v is None else f"{v*100:,.2f}%"
            rows=[["Metric", "Planned", "Actual", "Plan attainment"],
                ["Leads", fmt_count(metrics.get("planned_leads")), fmt_count(metrics.get("leads")), fmt_pct(metrics.get("lead_plan_attainment_pct"))],
                ["Applications", fmt_count(metrics.get("planned_applications")), fmt_count(metrics.get("applications")), fmt_pct(metrics.get("application_plan_attainment_pct"))],
                ["Enrollments", fmt_count(metrics.get("planned_enrollments")), fmt_count(metrics.get("enrollments")), fmt_pct(metrics.get("enrollment_plan_attainment_pct"))],
                ["Spend / budget", fmt_money(metrics.get("planned_budget")), fmt_money(metrics.get("spend_observed")), fmt_pct(metrics.get("budget_attainment_pct"))],
                ["Actual GSV", "N/A", fmt_money(metrics.get("actual_gsv")), "N/A"],
                ["Planned GSV", fmt_money(metrics.get("planned_gsv")), "N/A", "N/A"],
                ["GSV variance", "N/A", fmt_money(metrics.get("gsv_variance")), "N/A"],
                ["GSV attainment", fmt_money(metrics.get("planned_gsv")), fmt_money(metrics.get("actual_gsv")), fmt_pct(metrics.get("gsv_plan_attainment_pct"))]]
            story.extend([Paragraph(f"2. Plan vs Actual — {escape(str(source_choice))} sources", h_style)])
            add_table(rows)
    except Exception:
        # Do not block the report download if the optional live table cannot be recalculated.
        pass

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont(regular_font, 7)
        canvas.setFillColor(colors.HexColor("#687386"))
        canvas.drawString(16*mm, 9*mm, "Program Performance Analysis Agent")
        canvas.drawRightString(A4[0]-16*mm, 9*mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


# =========================================================
# RENDER AI DIAGNOSIS
# =========================================================

def render_ai_diagnosis(
    analysis_text,
):

    if not analysis_text:
        return


    text = str(
        analysis_text
    ).strip()


    text = re.sub(
        r"```(?:markdown|md|html)?",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = text.replace(
        "```",
        "",
    ).strip()

    # Keep percentage and percentage-point values consistent and readable.
    # Examples: 16.2918% -> 16.29%, -6.5910 pp -> -6.59 pp.
    def _round_percent_display(match):
        number = float(match.group(1).replace(",", ""))
        suffix = match.group(2)
        return f"{number:.2f}{suffix}"

    text = re.sub(
        r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(%|pp\b|percentage points?\b)",
        _round_percent_display,
        text,
        flags=re.IGNORECASE,
    )

    render_html(
        """
        <div class="ai-diagnosis-wrap">

            <div class="ai-diagnosis-header">

                <div class="ai-diagnosis-icon">
                    ✦
                </div>

                <div>

                    <div class="ai-diagnosis-title">
                        AI Business Diagnosis
                    </div>

                    <div class="ai-diagnosis-subtitle">
                        Evidence-based interpretation of the
                        current vs old batch performance
                    </div>

                </div>

            </div>

        </div>
        """
    )


    sections = []

    current_title = None
    current_lines = []


    for line in text.splitlines():

        stripped = line.strip()

        if re.match(
            r"^#{1,6}\s+",
            stripped,
        ):

            title = re.sub(
                r"^#{1,6}\s+",
                "",
                stripped,
            ).strip()


            if current_title:

                sections.append(
                    (
                        current_title,
                        "\n".join(
                            current_lines
                        ).strip(),
                    )
                )


            current_title = title
            current_lines = []

        else:

            current_lines.append(line)


    if current_title:

        sections.append(
            (
                current_title,
                "\n".join(
                    current_lines
                ).strip(),
            )
        )

    else:

        sections = [
            (
                "Executive Read",
                text,
            )
        ]


    def section_class(title):

        normalized = (
            str(title)
            .lower()
            .strip()
        )


        if "executive" in normalized:

            return "executive"


        if (
            "deteriorat" in normalized
            or "negative" in normalized
            or "red flag" in normalized
        ):

            return "negative"


        if "positive" in normalized:

            return "positive"


        if (
            "action" in normalized
            or "priority" in normalized
        ):

            return "actions"


        if "driver" in normalized:

            return "warning"


        return ""


    for title, content in sections:

        if not content:
            continue


        css_class = section_class(
            title
        )

        if re.search(r"plan\s*vs\s*actual|planned\s+versus\s+actual", str(title), re.I):
            left, right = st.columns([4, 1.25], vertical_alignment="center")
            with right:
                st.selectbox(
                    "Source",
                    options=SOURCE_FILTER_OPTIONS,
                    key="plan_actual_output_source_filter",
                    help="Recalculates only the Plan vs Actual table after the report has been generated.",
                    label_visibility="collapsed",
                )
            render_plan_vs_actual_output()
            continue

        body_html = markdown_to_html(
            content
        )


        render_html(
            f"""
            <div class="ai-section {css_class}">

                <div class="ai-section-title">
                    {html.escape(str(title))}
                </div>

                <div class="ai-section-body">
                    {body_html}
                </div>

            </div>
            """
        )

        # Add the historical-batch source tables button directly under this section.
        if "source-wise root-cause" in str(title).lower() or "source-wise analysis" in str(title).lower():
            if st.session_state.get("source_popup_batches", []):
                st.button(
                    "Click here to view other batches",
                    key="view_other_batch_source_tables",
                    type="secondary",
                    on_click=show_other_batch_source_tables,
                )


# =========================================================
# WELCOME / TRANSITION SCREEN
# =========================================================
# Show once when a fresh Streamlit session opens. Start loading the core
# datasets in a background worker immediately, while the welcome screen is
# visible. This hides most first-load data I/O behind the intro screen.
def _preload_startup_datasets():
    data_dir = APP_DIR / "data"
    primary_path = data_dir / "Program Batch Data.csv"
    advisor_path = data_dir / "Advisor Mix.csv"
    category_path = data_dir / "Category Analysis Data.csv"

    if not primary_path.exists():
        raise FileNotFoundError(f"Unified data source not found: {primary_path}")

    primary = normalize_source_columns(pd.read_csv(primary_path, low_memory=False))
    advisor = (
        pd.read_csv(advisor_path, low_memory=False)
        if advisor_path.exists() else pd.DataFrame()
    )
    category = (
        normalize_source_columns(pd.read_csv(category_path, low_memory=False))
        if category_path.exists() else pd.DataFrame()
    )
    return {"primary": primary, "advisor": advisor, "category": category}


if "welcome_intro_complete" not in st.session_state:
    st.session_state.welcome_intro_complete = False

# Keep one background task per Streamlit session. It continues running while
# the user views the welcome screen and is reused when Enter Dashboard is clicked.
if "startup_preload_future" not in st.session_state:
    if "startup_preload_executor" not in st.session_state:
        st.session_state.startup_preload_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="timespro-startup"
        )
    st.session_state.startup_preload_future = (
        st.session_state.startup_preload_executor.submit(_preload_startup_datasets)
    )

if not st.session_state.welcome_intro_complete:
    # Embed the official white/red TimesPro logo in the welcome panel.
    welcome_logo_path = next(
        (
            p for p in (
                APP_DIR / "timespro_dark_mode_logo.png",
                APP_DIR / "assets" / "timespro_dark_mode_logo.png",
            )
            if p.exists()
        ),
        None,
    )
    welcome_logo_html = ""
    if welcome_logo_path is not None:
        try:
            logo_b64 = base64.b64encode(welcome_logo_path.read_bytes()).decode("ascii")
            welcome_logo_html = (
                f'<img class="welcome-logo" src="data:image/png;base64,{logo_b64}" '
                'alt="TimesPro logo" />'
            )
        except Exception:
            welcome_logo_html = '<div class="welcome-logo-text">TIMES<span>PRO</span></div>'
    else:
        welcome_logo_html = '<div class="welcome-logo-text">TIMES<span>PRO</span></div>'

    st.markdown(
        f"""
        <style>
        .welcome-screen {{
            min-height: calc(100vh - 11rem);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            position: relative;
            overflow: hidden;
            border-radius: 28px;
            padding: 42px 24px;
            color: #F7F9FF;
            background:
              radial-gradient(circle at 50% 42%, rgba(39,112,255,.34), transparent 34%),
              linear-gradient(135deg, #06143D 0%, #09266D 52%, #160B4D 100%);
            border: 1px solid rgba(170,198,255,.24);
            box-shadow: 0 25px 80px rgba(0,0,0,.24);
            isolation: isolate;
            animation: welcomeFadeIn .75s ease-out both;
        }}
        /* Visible but restrained concentric waves: each ring is born at centre, expands and fades. */
        .welcome-screen:before, .welcome-screen:after {{
            content: ""; position: absolute; left: 50%; top: 50%;
            width: min(94vw, 1220px); height: min(94vw, 1220px);
            border: 2px solid rgba(183,211,255,.62); border-radius: 50%;
            pointer-events: none; z-index: 1;
            transform: translate(-50%, -50%) scale(.015);
            opacity: 0;
            box-shadow: 0 0 18px rgba(111,164,255,.22), inset 0 0 18px rgba(111,164,255,.10);
            animation: orbitRadiate 7.2s ease-out infinite;
            will-change: transform, opacity;
        }}
        .welcome-screen:after {{
            border-color: rgba(213,229,255,.52);
            animation-delay: -3.6s;
        }}
        .welcome-content {{ position: relative; z-index: 2; animation: riseIn 1s .15s both; }}
        .welcome-logo {{
            display: block; width: min(265px, 58vw); height: auto;
            max-height: 100px; object-fit: contain; margin: 0 auto 34px;
            filter: drop-shadow(0 8px 24px rgba(0,0,0,.18));
        }}
        .welcome-logo-text {{ font-size: 2.3rem; font-weight: 900; color: #fff; margin: 0 auto 30px; letter-spacing: -.04em; }}
        .welcome-logo-text span {{ color: #ff3042; }}
        .welcome-kicker {{ color: #8BB8FF; font-size: .78rem; letter-spacing: .22em; font-weight: 800; text-transform: uppercase; margin-bottom: 18px; }}
        .welcome-title {{ color: #fff; font-size: clamp(2rem, 5vw, 3.65rem); font-weight: 900; letter-spacing: -.045em; line-height: 1.08; margin: 0; }}
        .welcome-subtitle {{ color: #C8D8FF; font-size: 1.05rem; margin-top: 16px; }}
        .welcome-line {{ width: 150px; height: 4px; margin: 28px auto 0; border-radius: 9px; background: linear-gradient(90deg,#087BFF,#7A54E8,#FF3042); }}
        .welcome-spark {{
            display: inline-block; font-size: 2.55rem; margin-bottom: 18px;
            color: #F5F8FF; text-shadow: 0 0 10px rgba(180,210,255,.75), 0 0 26px rgba(85,145,255,.55);
            transform-origin: 50% 50%; animation: sparkFloat 2.8s ease-in-out infinite;
            will-change: transform, filter;
        }}
        @keyframes welcomeFadeIn {{ from {{opacity:0; transform:scale(.985)}} to {{opacity:1; transform:scale(1)}} }}
        
        @keyframes riseIn {{ from {{opacity:0; transform:translateY(22px)}} to {{opacity:1; transform:translateY(0)}} }}
        @keyframes orbitRadiate {{
            0% {{ transform:translate(-50%, -50%) scale(.015); opacity:0; border-color:rgba(205,225,255,.10); }}
            8% {{ opacity:.18; }}
            24% {{ opacity:.48; border-color:rgba(205,225,255,.58); }}
            52% {{ opacity:.34; border-color:rgba(160,200,255,.42); }}
            78% {{ opacity:.16; }}
            100% {{ transform:translate(-50%, -50%) scale(1.32); opacity:0; border-color:rgba(160,195,255,.08); }}
        }}
        @keyframes sparkFloat {{
            0%, 100% {{ transform:translateY(0) rotate(-5deg) scale(1); filter:drop-shadow(0 0 5px rgba(170,205,255,.35)); }}
            50% {{ transform:translateY(-9px) rotate(5deg) scale(1.16); filter:drop-shadow(0 0 15px rgba(170,205,255,.95)); }}
        }}
        /* Dark-red CTA with a visible, smooth glow-in / glow-out pulse. */
        @keyframes experienceButtonGlow {{
            0%, 100% {{
                background: rgba(67, 8, 28, .68);
                box-shadow: inset 0 1px 0 rgba(255,220,228,.12), 0 5px 18px rgba(0,0,0,.22), 0 0 5px rgba(220,35,78,.08);
                border-color: rgba(196,76,105,.42);
                filter: brightness(.92);
            }}
            50% {{
                background: rgba(112, 13, 43, .88);
                box-shadow: inset 0 1px 0 rgba(255,230,235,.28), 0 8px 25px rgba(0,0,0,.25), 0 0 22px rgba(235,35,85,.48), 0 0 48px rgba(205,24,68,.28);
                border-color: rgba(255,145,170,.88);
                filter: brightness(1.12);
            }}
        }}
        .st-key-enter_welcome_dashboard {{
            display: flex; justify-content: center; margin-top: -34px;
            position: relative; z-index: 25;
            animation: riseIn .8s .35s both;
        }}
        .st-key-enter_welcome_dashboard button {{
            width: min(360px, 82vw); min-height: 54px;
            color: #FFF8FA !important; font-weight: 750 !important;
            letter-spacing: .01em;
            background: rgba(67, 8, 28, .68);
            border: 1px solid rgba(196,76,105,.42);
            border-top-color: rgba(255,190,204,.65) !important;
            border-radius: 16px !important;
            animation: experienceButtonGlow 2.8s ease-in-out infinite;
            will-change: background, box-shadow, border-color, filter;
            backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
            transition: transform .22s ease, filter .22s ease;
        }}
        .st-key-enter_welcome_dashboard button:hover {{
            transform: translateY(-3px) scale(1.015);
            filter: brightness(1.13);
            box-shadow: 0 12px 34px rgba(0,0,0,.3), 0 0 30px rgba(230,42,88,.38) !important;
            border-color: rgba(255,166,185,.88) !important;
        }}
        @media (max-width: 640px) {{
            .welcome-screen {{ min-height: calc(100vh - 10rem); padding: 34px 18px; }}
            .welcome-logo {{ width: min(220px, 60vw); margin-bottom: 26px; }}
        }}
        @media (prefers-reduced-motion: reduce) {{{{ .welcome-screen,.welcome-content,.welcome-screen:before,.welcome-screen:after,.welcome-spark,.st-key-enter_welcome_dashboard,.st-key-enter_welcome_dashboard button {{{{ animation:none !important; }}}} }}}}
        </style>
        <div class="welcome-screen">
          <div class="welcome-content">
            {welcome_logo_html}
            <div class="welcome-spark">✦</div>
            <div class="welcome-kicker">TimesPro · Business Intelligence</div>
            <h1 class="welcome-title">Program Performance<br>Analysis Agent</h1>
            <div class="welcome-subtitle">Turning program data into clear business decisions</div>
            <div class="welcome-line"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # User-provided welcome audio. Keep the audio asset beside app.py in the repository.
    welcome_audio_path = Path(__file__).resolve().parent / "behind_the_glass.mp3.mpeg"
    welcome_audio_data = ""
    if welcome_audio_path.exists():
        welcome_audio_data = base64.b64encode(welcome_audio_path.read_bytes()).decode("ascii")

    # Place a compact, icon-only audio control over the lower-right corner of the welcome panel.
    st.markdown("""<style>
      div[data-testid="stIFrame"] { height: 46px !important; margin-top: -58px !important;
        margin-bottom: 12px !important; position: relative; z-index: 25; }
      div[data-testid="stIFrame"] iframe { height: 46px !important; }
    </style>""", unsafe_allow_html=True)

    audio_component_html = f"""<!doctype html>
    <html><head><style>
      html,body{{margin:0;background:transparent;overflow:hidden;font-family:Arial,sans-serif}}
      .sound-wrap{{height:44px;display:flex;justify-content:flex-end;align-items:center;padding-right:18px;box-sizing:border-box}}
      button{{width:40px;height:40px;display:flex;align-items:center;justify-content:center;
        border:1px solid rgba(205,220,255,.48);border-radius:50%;padding:0;
        color:#f1f5ff;background:rgba(12,25,54,.48);backdrop-filter:blur(12px);
        box-shadow:inset 0 1px 0 rgba(255,255,255,.16),0 4px 14px rgba(0,0,0,.18);
        cursor:pointer;transition:all .25s ease}}
      button:hover{{background:rgba(35,62,112,.82);border-color:rgba(225,235,255,.82);transform:scale(1.06)}}
      button:focus-visible{{outline:2px solid #b8d7ff;outline-offset:3px}}
      button:disabled{{opacity:.45;cursor:not-allowed}}
      button svg{{width:19px;height:19px;display:block;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}}
    </style></head><body>
      <div class="sound-wrap">
        <button id="soundToggle" type="button" aria-label="Play welcome audio" title="Play welcome audio"
          {"disabled" if not welcome_audio_data else ""}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></svg>
        </button>
      </div>
      {"<audio id='welcomeAudio' preload='auto' loop playsinline src='data:audio/mpeg;base64," + welcome_audio_data + "'></audio>" if welcome_audio_data else ""}
      <script>
      (()=>{{
        const button=document.getElementById('soundToggle');
        const audio=document.getElementById('welcomeAudio');
        if(!audio)return;
        let playing=false,fadeTimer=null;
        audio.volume=0;
        function fadeTo(target){{
          if(fadeTimer)clearInterval(fadeTimer);
          const start=audio.volume,steps=24;let n=0;
          fadeTimer=setInterval(()=>{{
            n++;audio.volume=Math.max(0,Math.min(1,start+(target-start)*(n/steps)));
            if(n>=steps){{clearInterval(fadeTimer);fadeTimer=null;}}
          }},35);
        }}
        button.addEventListener('click',async()=>{{
          if(!playing){{
            try{{
              await audio.play();
              playing=true;fadeTo(0.82);
              button.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></svg>';
              button.setAttribute('aria-label','Mute welcome audio');button.title='Mute welcome audio';
              button.setAttribute('aria-pressed','true');
            }}catch(e){{button.setAttribute('aria-label','Play welcome audio');button.title='Play welcome audio';}}
          }}else{{
            fadeTo(0);
            playing=false;
            button.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="m16 9 5 6m0-6-5 6"/></svg>';
            button.setAttribute('aria-label','Play welcome audio');button.title='Play welcome audio';
            button.setAttribute('aria-pressed','false');
            window.setTimeout(()=>{{if(!playing)audio.pause();}},900);
          }}
        }});
      }})();
      </script>
    </body></html>"""

    components.html(audio_component_html, height=46, scrolling=False)

    preload_future = st.session_state.startup_preload_future

    _, enter_col, _ = st.columns([1, 1.2, 1])
    with enter_col:
        if st.button("Experience Agent  →", type="secondary", use_container_width=True, key="enter_welcome_dashboard"):
            try:
                # Reuse the data prepared behind the welcome screen, then reveal
                # the dashboard with a short visual transition on the next run.
                st.session_state.startup_preloaded_data = preload_future.result()
                st.session_state.welcome_transition_once = True
                st.session_state.welcome_intro_complete = True
                st.rerun()
            except Exception as exc:
                st.error(f"Dashboard preparation failed: {exc}")
    st.stop()


# Global Apple-inspired UI sound layer. It is injected only in the dashboard,
# independently of the welcome-screen music control.
ui_sound_component = r"""<!doctype html>
<html><body style="margin:0;background:transparent"><script>
(() => {
  try {
    const host = window.parent;
    const doc = host.document;
    const KEY = '__timesproUiSoundControllerV2';

    // The controller and its listeners live in the parent document, not in
    // this short-lived Streamlit component iframe. Re-runs only refresh it.
    if (host[KEY]) {
      host[KEY].refresh();
      return;
    }

    let enabled = true;
    try { enabled = host.sessionStorage.getItem('timespro_ui_sounds') !== 'off'; } catch (_) {}
    let audioCtx = null;
    let lastPlayedAt = 0;

    const toggle = doc.createElement('button');
    toggle.id = 'timespro-ui-sound-toggle';
    toggle.type = 'button';
    toggle.setAttribute('aria-label', enabled ? 'Turn interface sounds off' : 'Turn interface sounds on');
    Object.assign(toggle.style, {
      position: 'fixed', right: '22px', top: '78px', zIndex: '2147483000',
      width: '42px', height: '42px', display: 'grid', placeItems: 'center',
      borderRadius: '50%', cursor: 'pointer', color: '#eef4ff',
      background: 'rgba(13,29,65,.72)', border: '1px solid rgba(196,216,255,.42)',
      boxShadow: '0 5px 18px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.12)',
      backdropFilter: 'blur(14px)', WebkitBackdropFilter: 'blur(14px)'
    });

    const iconOn = '<svg viewBox="0 0 24 24"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></svg>';
    const iconOff = '<svg viewBox="0 0 24 24"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="m16 9 5 6m0-6-5 6"/></svg>';
    const style = doc.createElement('style');
    style.textContent = '#timespro-ui-sound-toggle svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}#timespro-ui-sound-toggle:hover{transform:scale(1.07);box-shadow:0 0 18px rgba(139,184,255,.25)}';
    doc.head.appendChild(style);
    doc.body.appendChild(toggle);

    function paintToggle() {
      toggle.innerHTML = enabled ? iconOn : iconOff;
      toggle.title = enabled ? 'Interface sounds on' : 'Interface sounds off';
      toggle.setAttribute('aria-label', enabled ? 'Turn interface sounds off' : 'Turn interface sounds on');
    }

    function getAudioContext() {
      const Ctx = host.AudioContext || host.webkitAudioContext;
      if (!Ctx) return null;
      if (!audioCtx || audioCtx.state === 'closed') audioCtx = new Ctx();
      if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      return audioCtx;
    }

    function beep(freq, when, duration, volume) {
      const ctx = getAudioContext();
      if (!ctx) return;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, when);
      gain.gain.setValueAtTime(0.0001, when);
      gain.gain.exponentialRampToValueAtTime(volume, when + 0.009);
      gain.gain.exponentialRampToValueAtTime(0.0001, when + duration);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(when);
      osc.stop(when + duration + 0.015);
    }

    function play(kind) {
      if (!enabled) return;
      const now = Date.now();
      if (now - lastPlayedAt < 85) return;
      lastPlayedAt = now;
      const ctx = getAudioContext();
      if (!ctx) return;
      const t = ctx.currentTime + 0.003;
      if (kind === 'filter') {
        beep(987.77, t, 0.065, 0.014);
        beep(1318.51, t + 0.018, 0.075, 0.007);
      } else {
        beep(659.25, t, 0.055, 0.013);
        beep(987.77, t + 0.016, 0.065, 0.006);
      }
    }

    const selector = [
      'button', '[role="button"]', '[role="tab"]', '[role="option"]',
      '[role="menuitem"]', '[role="combobox"]', '[role="checkbox"]',
      '[role="radio"]', '[role="switch"]', 'select', 'input', 'textarea',
      'label', 'summary', '[data-baseweb="select"]',
      '[data-testid*="stSelectbox"]', '[data-testid*="stMultiSelect"]',
      '[data-testid*="stCheckbox"]', '[data-testid*="stRadio"]',
      '[data-testid*="stToggle"]', '[data-testid*="stExpander"]',
      '[data-testid*="stDateInput"]', '[data-testid*="stSlider"]',
      '[data-testid*="stDownloadButton"]', '[data-testid*="stFileUploader"]'
    ].join(',');

    function asElement(target) {
      if (!target) return null;
      if (target.nodeType === 1) return target;
      return target.parentElement || null;
    }

    function findInteractive(target) {
      const el = asElement(target);
      if (!el || typeof el.closest !== 'function') return null;
      return el.closest(selector);
    }

    toggle.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      enabled = !enabled;
      try { host.sessionStorage.setItem('timespro_ui_sounds', enabled ? 'on' : 'off'); } catch (_) {}
      paintToggle();
      if (enabled) play('tap');
    });

    // Capture both pointer and keyboard/programmatic click paths. A short
    // de-duplication interval prevents double sounds for a single interaction.
    function onInteraction(event) {
      const el = asElement(event.target);
      if (!el || (el.closest && el.closest('#timespro-ui-sound-toggle'))) return;
      const target = findInteractive(el);
      if (!target) return;
      const isFilter = target.matches(
        'select,input,textarea,label,[role="option"],[role="combobox"],[role="checkbox"],[role="radio"],[role="switch"],[data-baseweb="select"],[data-testid*="stSelectbox"],[data-testid*="stMultiSelect"],[data-testid*="stCheckbox"],[data-testid*="stRadio"],[data-testid*="stToggle"],[data-testid*="stDateInput"],[data-testid*="stSlider"]'
      );
      play(isFilter ? 'filter' : 'tap');
    }

    doc.addEventListener('pointerdown', onInteraction, true);
    doc.addEventListener('click', onInteraction, true);
    doc.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') onInteraction(event);
    }, true);

    paintToggle();
    host[KEY] = {
      refresh: () => {
        if (!doc.body.contains(toggle)) doc.body.appendChild(toggle);
        paintToggle();
        if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      }
    };
  } catch (err) {
    // Fail silently so the app remains usable if the browser blocks audio.
  }
})();
</script></body></html>"""
components.html(ui_sound_component, height=0, scrolling=False)


# A one-time reveal animation runs immediately after the welcome screen closes.
# Streamlit still performs its normal rerun, but the user sees a smooth fade
# instead of an abrupt visual replacement.
if st.session_state.pop("welcome_transition_once", False):
    st.markdown(
        """
        <style>
        @keyframes dashboardContentReveal {
            0% { opacity: 0; transform: translateY(12px) scale(.995); filter: blur(3px); }
            65% { opacity: 1; filter: blur(0); }
            100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
        }
        @keyframes welcomeCurtainFade {
            0% { opacity: 1; }
            100% { opacity: 0; visibility: hidden; }
        }
        section[data-testid="stMain"] {
            animation: dashboardContentReveal 1.05s cubic-bezier(.2,.75,.25,1) both;
        }
        .dashboard-transition-curtain {
            position: fixed; inset: 0; z-index: 999999;
            pointer-events: none;
            background:
              radial-gradient(circle at 50% 42%, rgba(39,112,255,.28), transparent 38%),
              linear-gradient(135deg, #06143D 0%, #09266D 52%, #160B4D 100%);
            animation: welcomeCurtainFade 1.05s ease-in-out forwards;
        }
        @media (prefers-reduced-motion: reduce) {
            section[data-testid="stMain"], .dashboard-transition-curtain { animation: none !important; }
            .dashboard-transition-curtain { display: none; }
        }
        </style>
        <div class="dashboard-transition-curtain"></div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_primary_data():
    """Load the unified dataset used by the overall analysis tool."""
    data_path = APP_DIR / "data" / "Program Batch Data.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Unified data source not found: {data_path}. "
            "Place Batch_wise_program_data.csv inside the data/ folder."
        )
    return normalize_source_columns(pd.read_csv(data_path, low_memory=False))


try:

    _startup_data = st.session_state.get("startup_preloaded_data")
    raw_df = (
        _startup_data["primary"]
        if isinstance(_startup_data, dict) and "primary" in _startup_data
        else load_primary_data()
    )

except Exception as exc:

    st.error(
        f"Unable to load primary data: {exc}"
    )

    st.stop()


# Backward-compatible alias used by the existing Program Check helpers.
# The retired check dataset is represented by the unified primary dataset.
check_df = raw_df


@st.cache_data
def load_advisor_mix():
    advisor_path = APP_DIR / "data" / "Advisor Mix.csv"
    if not advisor_path.exists():
        return pd.DataFrame()
    return pd.read_csv(advisor_path, low_memory=False)


advisor_df = (
    _startup_data.get("advisor", pd.DataFrame())
    if isinstance(_startup_data, dict)
    else load_advisor_mix()
)


# =========================================================
# HEADER
# =========================================================

header_left, header_right = st.columns(
    [7.5, 2.5],
    vertical_alignment="center",
)


with header_left:

    try:

        # Use the supplied TimesPro logo for the active theme.
        logo_filename = (
            "timespro_dark_mode_logo.png"
            if st.session_state.dark_mode
            else "timespro_light_mode_logo.png"
        )

        logo_candidates = [
            APP_DIR / logo_filename,
            APP_DIR / "assets" / logo_filename,
        ]

        logo_path = next(
            (p for p in logo_candidates if p.exists()),
            None,
        )

        if logo_path is None:
            raise FileNotFoundError(
                f"Logo not found: {logo_filename}"
            )

        st.image(
            str(logo_path),
            width=205,
        )

    except Exception:

        render_html(
            """
            <div class="logo-fallback">
                TIMES<span>PRO</span>
            </div>
            """
        )


with header_right:

    help_col, theme_col = st.columns([1.35, 1], vertical_alignment="center")

    with help_col:
        # Compact, gently breathing shortcut to the explainer page.
        st.markdown(
            """
            <style>
            @keyframes howHelpBreath {
                0%, 100% { opacity: .62; transform: translateY(0) scale(1); }
                50% { opacity: 1; transform: translateY(-1px) scale(1.035); }
            }
            div.st-key-header_how_it_works button {
                background: transparent !important; border: 0 !important;
                color: rgba(226,235,255,.86) !important; padding: 5px 2px !important;
                font-size: 13px !important; font-weight: 600 !important;
                white-space: nowrap !important; box-shadow: none !important;
                animation: howHelpBreath 2.8s ease-in-out infinite;
            }
            div.st-key-header_how_it_works button:hover {
                color: #ffffff !important; background: rgba(255,255,255,.06) !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        if st.button("ⓘ  How it works", key="header_how_it_works", help="See how the analysis engine works", use_container_width=True):
            st.session_state["show_how_it_works"] = True
            st.rerun()

    with theme_col:
        toggle_label = (
            "☾   Dark"
            if st.session_state.dark_mode
            else "☀   Light"
        )

        theme_switch = st.toggle(
            toggle_label,
            value=st.session_state.dark_mode,
            key="theme_switch",
        )

        if theme_switch != st.session_state.dark_mode:
            st.session_state.dark_mode = theme_switch
            st.rerun()


# =========================================================
# TITLE
# =========================================================

render_html(
    """
    <div class="main-title">
        Program Performance Analysis Agent
    </div>
    """
)


render_html(
    """
    <div class="main-subtitle">
        Business intelligence for Finance &amp; Marketing
    </div>
    """
)


render_html(
    """
    <div class="brand-accent"></div>
    """
)

# Source classification is available to individual analysis modules, but no
# app-wide source filter is applied. Each section owns its own scoped selector.
selected_source_filter = "All"

# =========================================================
# PAGE NAVIGATION
# =========================================================

# Main navigation: core analysis pages plus the dedicated launch-planning workspace.
# The explainer is opened only through the compact header shortcut.
_allowed_analysis_pages = ["Program Analysis", "Category Analysis", "Optimal Launch Metrics"]
if st.session_state.get("main_analysis_page") not in _allowed_analysis_pages:
    st.session_state["main_analysis_page"] = "Program Analysis"

selected_page = st.radio(
    "Choose analysis page",
    _allowed_analysis_pages,
    horizontal=True,
    key="main_analysis_page",
    label_visibility="collapsed",
)
if st.session_state.get("show_how_it_works", False):
    selected_page = "How It Works"

if selected_page == "Program Analysis":

    # =========================================================
    # BUSINESS OBJECTIVE
    # =========================================================

    render_html(
        """
        <div class="objective-card">

            <div class="objective-icon">
                🎯
            </div>

            <div class="objective-content">

                <div class="objective-title">
                    Business Objective
                </div>

                <div class="objective-text">
                    Assess business performance, pinpoint areas of deterioration,
                    identify key drivers, and prioritize Finance and Marketing actions.
                </div>

            </div>

        </div>
        """
    )


    # =========================================================
    # SOURCE FILTER
    # =========================================================

    filtered_result = apply_complete_rows_filter(
        raw_df,
        complete_rows_only=True,
    )


    if isinstance(
        filtered_result,
        tuple,
    ):

        df = filtered_result[0]

    else:

        df = filtered_result


    # =========================================================
    # CURRENT PROGRAMS
    # =========================================================

    primary_programs = []

    if "program_code" in df.columns:

        primary_programs = clean_unique_values(
            df["program_code"].tolist()
        )


    check_programs = []

    if (
        check_df is not None
        and "program_code" in check_df.columns
    ):

        check_programs = clean_unique_values(
            check_df["program_code"].tolist()
        )


    try:

        current_batches = _current_batch_codes(
            df
        )

    except Exception:

        current_batches = []


    current_batches = clean_unique_values(
        list(current_batches)
    )


    current_batches = sorted(
        set(current_batches)
        |
        set(check_programs)
    )


    # =========================================================
    # OLD BATCH RELATIONSHIP
    # =========================================================

    def get_old_batches(new_batch):
        """Return selectable historical batches for the selected program.

        Include (1) available batches in the explicit previous_batch_code lineage,
        and (2) earlier numbered batches with the same program prefix. The second
        rule allows valid historical comparisons when the data's previous-batch
        pointer skips a batch (for example, CQF_09 points to CQF_07, while CQF_08
        exists as another earlier CQF batch).
        """
        if not new_batch or str(new_batch).strip().lower() in {"", "select a program", "nan", "none", "<na>"}:
            return []

        relationship_frames = []
        all_codes = set()
        for frame in (check_df, df):
            if frame is None or frame.empty or "program_code" not in frame.columns:
                continue
            all_codes.update(
                str(value).strip()
                for value in frame["program_code"].dropna().tolist()
                if str(value).strip() and str(value).strip().lower() not in {"nan", "none", "<na>"}
            )
            if "previous_batch_code" in frame.columns:
                relationship_frames.append(frame[["program_code", "previous_batch_code"]].copy())

        new_batch = str(new_batch).strip()
        previous_by_program = {}
        if relationship_frames:
            relationships = pd.concat(relationship_frames, ignore_index=True)
            for program, previous in relationships.itertuples(index=False, name=None):
                if pd.isna(program) or pd.isna(previous):
                    continue
                program, previous = str(program).strip(), str(previous).strip()
                if program.lower() in {"", "nan", "none", "<na>"} or previous.lower() in {"", "nan", "none", "<na>"}:
                    continue
                previous_by_program.setdefault(program, [])
                if previous not in previous_by_program[program]:
                    previous_by_program[program].append(previous)

        # Follow explicit historical links first.
        historical = []
        visited = {new_batch}
        frontier = [new_batch]
        while frontier:
            current = frontier.pop(0)
            for previous in previous_by_program.get(current, []):
                if previous in visited:
                    continue
                visited.add(previous)
                if previous in all_codes:
                    historical.append(previous)
                    frontier.append(previous)

        # Also include earlier numbered batches sharing the same prefix, even if
        # the explicit pointer skips them. Example: CQF_09 -> CQF_07, but CQF_08
        # is still offered as a historical comparison because it exists in data.
        import re
        match = re.match(r"^(.*?)(\d+)$", new_batch)
        if match:
            prefix, current_number = match.group(1), int(match.group(2))
            same_family = []
            for code in all_codes:
                candidate = re.match(r"^(.*?)(\d+)$", code)
                if not candidate or candidate.group(1) != prefix:
                    continue
                number = int(candidate.group(2))
                if number < current_number:
                    same_family.append((number, code))
            # Newest earlier batches first; avoid duplicating lineage entries.
            for _, code in sorted(same_family, reverse=True):
                if code not in visited:
                    historical.append(code)
                    visited.add(code)

        return historical


    # =========================================================
    # PROGRAM SELECTION
    # =========================================================

    render_html(
        """
        <div class="selection-header">

            <div class="selection-bar"></div>

            <div class="selection-title">
                Program Selection
            </div>

        </div>
        """
    )


    render_html(
        """
        <div class="selection-description">
            Choose the program and batch to analyse performance.
        </div>
        """
    )


    new_col, old_col = st.columns(
        [1, 1],
        gap="large",
    )


    with new_col:

        render_html(
            """
            <div class="batch-heading">

                <div class="batch-icon">
                    🎓
                </div>

                <div class="batch-title">
                    New Batch
                </div>

            </div>
            """
        )


        new_options = (
            ["Select a program"]
            +
            current_batches
        )


        default_new = (
            st.session_state.selected_program
        )


        if default_new not in new_options:

            default_new = "Select a program"


        selected_new = st.selectbox(
            "New Batch",
            new_options,
            index=new_options.index(
                default_new
            ),
            label_visibility="collapsed",
            key="new_batch_selector",
        )

        # Clear the Old Batch selection whenever New Batch changes. Otherwise,
        # Streamlit session state can carry old selections into the next program
        # and they may be unintentionally included in the next analysis.
        previous_new_batch = st.session_state.get("_last_new_batch_for_old_selector")
        if previous_new_batch != selected_new:
            st.session_state["selected_old_batch"] = []
            if "old_batch_selector" in st.session_state:
                st.session_state["old_batch_selector"] = []
            st.session_state["_last_new_batch_for_old_selector"] = selected_new

        if selected_new != "Select a program":

            st.session_state.selected_program = (
                selected_new
            )


    with old_col:

        render_html(
            """
            <div class="batch-heading">

                <div class="batch-icon">
                    👥
                </div>

                <div class="batch-title">
                    Old Batch
                </div>

            </div>
            """
        )


        if selected_new != "Select a program":

            old_options = get_old_batches(
                selected_new
            )

        else:

            old_options = []


        # Allow selecting more than one historical batch.
        if not old_options:
            old_options = []

        # Use the widget's own session-state value as the source of truth.
        # The previous implementation copied a second state value back into
        # the widget on every rerun, which could erase a newly selected batch.
        previous_selected = st.session_state.get("old_batch_selector", [])
        if isinstance(previous_selected, str):
            previous_selected = [previous_selected] if previous_selected in old_options else []
        elif not isinstance(previous_selected, (list, tuple, set)):
            previous_selected = []
        else:
            previous_selected = [item for item in previous_selected if item in old_options]

        # Sanitize stale selections before instantiating the widget.
        st.session_state["old_batch_selector"] = previous_selected[:3]
        selected_old = st.multiselect(
            "Old Batch",
            options=old_options,
            placeholder="Select up to 3 old batches",
            label_visibility="collapsed",
            key="old_batch_selector",
            max_selections=3,
        )

        # Keep session state aligned with the maximum allowed historical selection.
        selected_old = list(selected_old)[:3]
        st.session_state.selected_old_batch = selected_old



    program_code = (
        None
        if selected_new == "Select a program"
        else selected_new
    )


    # Existing source-analysis functions compare against one previous batch at a time.
    # Keep the full selection for the UI/session state and use the first selected
    # batch for that single-batch comparison path. Batch Analysis independently
    # traces and compares the available historical lineage.
    old_batch_codes = list(dict.fromkeys(selected_old))[:3] if selected_old else []
    old_batch_code = old_batch_codes[0] if old_batch_codes else None


    # =========================================================
    # SOURCE PREVIEW
    # =========================================================

    @st.dialog(
        "Source Data Preview",
        width="large",
    )
    def show_data_preview():

        st.caption("Unified source: data/Program Batch Data.csv")
        st.dataframe(
            df,
            width="stretch",
            height=500,
            hide_index=True,
        )


    # =========================================================
    # ANALYSIS TYPE
    # =========================================================
    # Analysis type selection is intentionally hidden. This tool always runs
    # Overall program analysis.
    analysis_type = "Overall program analysis"


    # =========================================================
    # ACTION BUTTONS
    # =========================================================

    render_html(
        """
        <div style="height:12px;"></div>
        """
    )


    button_left, button_middle, button_space = st.columns(
        [2.0, 2.0, 3.1],
        gap="small",
    )


    with button_left:

        preview_clicked = st.button(
            "▣   Source Data Preview",
            type="secondary",
            width="stretch",
            key="source_preview",
        )


    with button_middle:

        run_analysis = st.button(
            "✦   Generate Analysis",
            type="primary",
            width="stretch",
            key="generate_analysis",
        )


    if preview_clicked:

        show_data_preview()


    # =========================================================
    # GENERATE ANALYSIS
    # =========================================================

    if run_analysis:

        if analysis_type not in {"Source analysis", "Batch Analysis", "Overall program analysis"}:

            st.info(
                f"{analysis_type} is planned but not connected yet. "
                "Source analysis, Batch Analysis, and Overall program analysis are available now."
            )

        elif not program_code:

            st.warning("Please select a New Batch first.")

        elif analysis_type == "Overall program analysis":

            primary_data_path = APP_DIR / "data" / "Program Batch Data.csv"
            advisor_data_path = APP_DIR / "data" / "Advisor Mix.csv"
            selected_old_for_analysis = list(dict.fromkeys(
                code for code in old_batch_codes if code in old_options
            ))[:3]
            st.session_state["plan_actual_program_code"] = program_code
            st.session_state["plan_actual_old_batches"] = selected_old_for_analysis
            st.session_state.source_popup_batches = selected_old_for_analysis
            st.session_state.source_popup_new_batch = program_code
            cache_key = make_cache_key(
                program_code=program_code,
                primary_data_path=primary_data_path,
                advisor_data_path=advisor_data_path,
                prompt_version="overall-program-prompt-v10-full-program-executive-synthesis",
                selected_old_batches=selected_old_for_analysis,
            )

            with st.container():
                try:
                    # The process-local lock avoids duplicate same-key OpenAI calls in this worker.
                    # GitHub stores reports across users and app restarts.
                    with get_process_lock(cache_key):
                        cached = get_cached_report(cache_key)
                        cache_diagnostic = get_cache_diagnostic()
                        if cached:
                            answer = cached["report"]
                            metadata = cached.get("metadata", {})
                            st.session_state.analysis_report = {
                                "found": True,
                                "analysis_type": "Overall program analysis",
                                "program_code": program_code,
                                "compared_batches": metadata.get("compared_batches", [program_code] + selected_old_for_analysis),
                                "selected_old_batches": metadata.get("selected_old_batches", selected_old_for_analysis),
                                "cache_status": "hit",
                            }
                            st.session_state.analysis_text = answer
                        else:
                            overall_result = build_overall_program_analysis(
                                raw_df=raw_df,
                                program_code=program_code,
                                advisor_df=advisor_df,
                                selected_old_batches=selected_old_for_analysis,
                                            )
                            if overall_result.get("error"):
                                st.error(overall_result["error"])
                                st.stop()

                            # Compact JSON reduces prompt size and latency without changing evidence.
                            overall_payload = json.dumps(
                                overall_result,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                default=str,
                            )
                            overall_prompt = f"""Write a concise, executive-ready Overall Program Analysis for {program_code}. Use ONLY the JSON evidence below; never invent data or causes. Missing values are N/A.

    REQUIRED OUTPUT — preserve this approved section order and naming exactly; do not invent extra top-level sections:
    1. “Executive Diagnosis + Summary of Reason”: start with one concise paragraph (maximum 2 sentences) stating whether the program is doing well, poorly, or mixed against plan and history. Follow with 4–6 short, evidence-backed bullets explaining the largest drivers.
    CRITICAL SCOPE RULE FOR THE EXECUTIVE SUMMARY: This summary is ALWAYS a full-program diagnosis based on the complete All-sources evidence in this JSON, regardless of whether the user later selects All, Paid, or Non-Paid in the interactive Plan vs Actual selector. Do not use, infer, or inherit the interactive selector state when writing this section. The Paid/Non-Paid comparison, historical comparisons, source-wise diagnosis, funnel metrics, spend efficiency, and all other analysis evidence must be considered together. The interactive source selector is allowed to recalculate ONLY the separate “Plan vs Actual” table after generation; it must never change the executive summary or its verdict.
    OVERALL VERDICT RULE: Do not classify the program as “mixed” or “doing well” merely because leads, applications, enrollments, or GSV exceeded plan. Evaluate at least these dimensions together: (a) plan attainment, (b) Paid versus Non-Paid lead and enrollment contribution and L2E, (c) current versus historical batch outcomes, (d) funnel conversion rates, (e) observed CPL/CAC and spend versus budget, and (f) material source-level weaknesses. If plan attainment is positive but historical outcomes, conversion, or acquisition efficiency materially deteriorated, explicitly describe the program as underperforming overall / mixed with material weaknesses, and make those weaknesses prominent in the opening paragraph. Use “mixed” only when the positive and negative evidence is genuinely balanced; if the majority of commercially important dimensions deteriorated, say “underperforming” even when plan volume was exceeded. Never allow strong top-of-funnel volume to conceal weak downstream conversion or poor acquisition efficiency. State clearly which dimension is positive and which is weak.
    SUMMARY SYNTHESIS RULE: Build the paragraph and bullets after reviewing the full evidence across the entire report, not from the Plan vs Actual metrics alone. The summary must surface the most material positive and negative findings from the other sections too, especially historical batch comparisons, Paid/Non-Paid conversion differences, source-level concentration, funnel deterioration, and CPL/CAC. Avoid repeating the same fact in multiple bullets; combine related evidence into concise management-level insights.
    CRITICAL PAID VS NON-PAID REQUIREMENT FOR THE FIRST TWO BULLETS: The first TWO bullets must explicitly mention and compare Paid and Non-Paid performance within those same bullets; do NOT create separate bullets solely for Paid and Non-Paid. Use the `source_performance` rows in the current batch evidence and classify source names case-insensitively as Paid = google, facebook, linkedin, affiliate; Non-Paid = every other source. Aggregate each group’s leads, applications, and enrollments by summing the source rows, then calculate group L2E = enrollments / leads and each group’s share of total leads and enrollments. In the first bullet, combine overall plan attainment with a concise Paid-vs-Non-Paid comparison. In the second bullet, state the most decision-relevant contrast in lead share, enrollment share, and L2E, explaining whether the combined result masks weaker Paid conversion. Use only supported metrics; if a group has no rows or denominators are unavailable, say the comparison is unavailable rather than guessing. Keep each bullet concise (preferably no more than two lines). Do not add a separate Paid/Non-Paid bullet later unless a distinct source-level finding materially adds new information.
    Immediately after section 1, add a new section titled “Where it went wrong”. Keep this section focused on why the program is underperforming or mixed, using 4–5 numbered, concise evidence-backed points. Explicitly compare plan vs actual and the selected current batch vs the previous and previous-to-previous batches where available. Quantify the gaps with actual values and percentages/percentage points. Do not assume a metric is bad merely because it changed: interpret conversion rates as higher-is-better and CPL/CAC as lower-is-better. Distinguish observed facts from hypotheses, and say when evidence is insufficient. Include two transparent ratings when the required data exists: (a) “Plan attainment rating” based on the average attainment of available planned leads, applications, enrollments, and GSV metrics (cap each attainment at 100% for scoring; exclude unavailable plan metrics), with 90–100 = Good, 75–89 = Watch, below 75 = Poor; show the underlying attainment percentage and metrics included; and (b) “Historical comparison rating” based on direction-aware comparison of available leads, applications, enrollments, L2W, L2A, L2E, W2A, A2E, CPL, and CAC against each available prior batch (higher is better for volumes/conversion rates; lower is better for CPL/CAC). Label this Good if more than half of comparable metrics improved, Mixed if improvements and declines are tied or neither side has a majority, and Poor if more than half deteriorated. Show the counts improved/declined/unchanged and never calculate a rating when evidence is insufficient. Do not treat missing values as zero and do not fabricate an overall score if the needed fields are unavailable.
    2. “Plan vs Actual”: use the separate `plan_vs_actual_metrics` object in the evidence JSON for the full source mix. Show leads, applications, enrollments, observed spend vs planned budget, Actual GSV, Planned GSV, GSV variance, and plan attainment where available. This section alone will be interactively recalculated from source rows after generation; this must not alter the already-generated full-program Executive Diagnosis or any other narrative analysis.
    3. “Current vs previous batch”, containing exactly these subsections:
       - “3.1 Volume and commercial outcomes”: leads, warm leads, applications, enrollments, program fee, Actual GSV.
       - “3.2 Conversion and acquisition efficiency”: L2W, L2A, L2E, W2A, A2E, CPL, CAC.
       Compare the current batch with every selected Old Batch in the evidence (up to three old batches, four total). Include each selected batch as its own value column and comparison. Show absolute values in batch-value columns. Show percentage change for counts/costs and percentage-point (pp) change for rates. Arrow markers only: [[UP]] = green ↑ for positive mathematical change; [[DOWN]] = red ↓ for negative mathematical change. No circles/dots. Keep program fee neutral. Do not reverse arrows based on whether a metric is desirable; arrows indicate the sign of the change.
    4. “Source-wise root-cause analysis”: provide a concise executive diagnosis followed by a source table that includes lead/application/enrollment contribution shares, funnel conversion rates, weakest stage versus the program blended benchmark, estimated enrollment gap versus the program blended L2E benchmark, impact priority, spend coverage, observed CPL and observed CAC. Use the supplied Python-computed impact estimates; do not recalculate them. Conversion ranking eligibility uses max(10 leads, 3% of program leads). Prioritize sources by estimated business impact, not merely lowest conversion. Explain that enrollment-gap estimates are counterfactual benchmarks, not causal attribution or guaranteed recoverable enrollments. Separate observed facts from hypotheses, and disclose incomplete spend coverage. Discuss volume contribution, conversion efficiency, commercial efficiency, and impact prioritization.
    5. “Advisor-tenure mix”: include only if data is available. Rank tenure groups using equal-weight score (L2W + L2E) / 2; discuss top/bottom groups with lead volumes and clarify that associations do not establish causation. Add a brief 1–2 sentence experience interpretation directly under this section: lower tenure-month values mean more experienced advisors, while higher tenure-month values mean less experienced advisors. Relate the observed performance of the tenure groups to this experience scale only where the table supports it; do not infer causation.
    6. “Prioritized actions”: give 3–5 actionable steps tied to findings, including what Finance/Marketing should validate when evidence cannot establish a cause.

    RULES: Actual GSV = enrollments × program-level fee (fee repeats across source rows; use once). Planned_GSV is in crore units and must be converted to rupees × 10,000,000; label this assumption. Spend may be incomplete; describe CPL/CAC as observed-spend metrics. Rates are ratios; show percentage-point changes. Do not add a separate Metric Scorecard; the specifically requested “Where it went wrong” section is required and should not be duplicated elsewhere. Do not invent missing metrics or causal explanations. Use valid Markdown tables. Aim for moderate detail: useful interpretation, not a terse summary or a long essay.

    EVIDENCE JSON:
    {overall_payload}
    """.strip()

                            try:
                                client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
                                model = st.secrets.get("OPENAI_MODEL", "gpt-5.6")
                                response = client.responses.create(
                                    model=model,
                                    instructions=(
                                        "You are a senior marketing analytics consultant. Follow the requested report "
                                        "structure exactly. Return complete Markdown with numbered headings and valid Markdown "
                                        "tables. Never invent metrics, history, or causes. Use N/A when evidence is unavailable."
                                    ),
                                    input=overall_prompt,
                                    max_output_tokens=5200,
                                    reasoning={"effort": "low"},
                                )
                                answer = (response.output_text or "").strip()

                                # Validate the required new section before caching the report.
                                # If the model omits it, ask for only that missing section and insert it
                                # immediately after the Executive Diagnosis section.
                                if answer and "where it went wrong" not in answer.lower():
                                    repair = client.responses.create(
                                        model=model,
                                        instructions=(
                                            "Write only the missing Markdown section requested. "
                                            "Use only the supplied evidence, do not invent values, "
                                            "and return a section heading plus 4-5 concise points."
                                        ),
                                        input=(
                                            f"Add a section titled 'Where it went wrong' for program {program_code}. "
                                            "Include 4-5 evidence-backed points comparing plan vs actual and current "
                                            "batch vs up to two prior batches where available. Include plan-attainment "
                                            "and historical-comparison ratings only when evidence is sufficient. "
                                            "Place this section after 'Executive Diagnosis + Summary of Reason'. "
                                            "Do not repeat other sections.\n\nEVIDENCE JSON:\n"
                                            + overall_payload
                                        ),
                                        max_output_tokens=1600,
                                        reasoning={"effort": "low"},
                                    )
                                    missing_section = (repair.output_text or "").strip()
                                    if missing_section:
                                        # Insert directly after the first executive-diagnosis section block.
                                        next_heading = re.search(r"(?m)^##?\\s+(?:2[.)]?\\s*)?(?:Plan vs Actual|Planned versus actual)", answer, re.I)
                                        if next_heading:
                                            answer = answer[:next_heading.start()].rstrip() + "\\n\\n" + missing_section + "\\n\\n" + answer[next_heading.start():]
                                        else:
                                            answer = answer.rstrip() + "\\n\\n" + missing_section
                            except Exception:
                                # Deterministic fallback remains available if AI is unavailable.
                                answer = format_overall_program_fallback(overall_result)

                            answer = answer or format_overall_program_fallback(overall_result)
                            section_statuses = build_section_performance_statuses(overall_result)
                            answer = add_section_performance_statuses(answer, section_statuses)
                            compared_batches = [
                                x.get("program_code") for x in overall_result.get("batches", [])
                            ]
                            # Cache only a complete non-empty report. A GitHub outage does not
                            # block the user; it simply means this result may not be shared.
                            cache_saved = put_cached_report(
                                cache_key,
                                answer,
                                metadata={
                                    "program_code": program_code,
                                    "compared_batches": [program_code] + selected_old_for_analysis,
                                    "selected_old_batches": selected_old_for_analysis,
                                    "analysis_type": "Overall program analysis",
                                    "prompt_version": "overall-program-prompt-v4-selected-batches-up-to-four",
                                },
                            )
                            st.session_state.analysis_report = {
                                "found": True,
                                "analysis_type": "Overall program analysis",
                                "program_code": program_code,
                                "compared_batches": compared_batches,
                                "cache_status": "saved" if cache_saved else "not_saved",
                            }
                            st.session_state.analysis_text = answer

                except Exception as exc:
                    st.session_state.analysis_report = {
                        "found": False,
                        "analysis_type": "Overall program analysis",
                        "message": str(exc),
                    }
                    st.session_state.analysis_text = None
                    st.error(f"Overall program analysis failed: {exc}")

        elif analysis_type == "Batch Analysis":

            if not old_batch_codes:
                st.warning("Please select one or more Old Batches for comparison.")
                st.stop()

            with st.spinner("Analyzing the New Batch against your selected Old Batches..."):
                try:
                    # Include exactly the user's selected old batches, up to three.
                    # Combined with the selected new batch, the report covers at most four batches.
                    selected_old_for_analysis = list(dict.fromkeys(
                        code for code in old_batch_codes if code in old_options
                    ))[:3]
                    batch_result = analyze_batch_history(
                        raw_df,
                        program_code=program_code,
                        max_batches=4,
                        selected_old_batches=selected_old_for_analysis,
                    )
                    batch_markdown = format_batch_analysis_markdown(batch_result)
                    st.session_state.analysis_report = {
                        "found": True,
                        "analysis_type": "Batch Analysis",
                        "program_code": program_code,
                        "batch_lineage": batch_result.get("lineage_newest_first", []),
                        "selected_old_batches": selected_old_for_analysis,
                    }
                    batch_payload = json.dumps(batch_result, ensure_ascii=False, indent=2, default=str)
                    # Keep the LLM context compact: the structured package is authoritative,
                    # while the deterministic Markdown remains available as a complete fallback.
                    prompt = f"""Create a concise, complete Batch Analysis for {program_code} using ONLY the JSON evidence below.

    Rules:
    - Python-calculated values are authoritative. Do not recalculate, invent numbers, or infer unsupported causes.
    - Compare only program_code values that actually exist in the supplied dataset and are present in the provided batches/lineage.
    - A previous_batch_code value that does not exist as a program_code is a dangling reference, NOT an available historical batch. Mention it only as "referenced but not found in dataset"; never add it as a batch row, metric column, or comparison.
    - Treat missing values as unavailable, not zero. Flag incomplete spend coverage and selling-window differences where relevant.
    - Separate observations from hypotheses; use pp for differences between percentages.
    - Use compact, valid Markdown tables only where they add value. Do not reproduce every metric multiple times.
    - Keep narrative concise: prioritize the largest quantified changes, persistent trends, reversals, plan gaps, and practical next actions.
    - Analyze exactly the batches selected by the user: the selected New Batch plus each selected Old Batch, capped at the first 3 selected Old Batches. The total must never exceed 4 batches. If the user selects 1, 2, or 3 Old Batches, analyze only those selected batches; do not add extra historical batches. If more than 3 Old Batches are submitted by stale state or another caller, use only the first 3 selected Old Batches. Planned-versus-actual comparisons must cover every included batch where plan data exists.
    - Explicitly analyze total_program_fee (or legacy total_program_fees, if present) as the program price point across batches: show fee changes in amount and percentage, and explain whether fee movement may affect GSV.
    - Explicitly include the deterministic GSV impact decomposition when available: enrollment-volume effect versus fee/price effect. State whether it reconciles to observed GSV change; if not, explain that the attribution is incomplete and do not overstate it.
    - Treat total_program_fee (or legacy total_program_fees) as a program-level value repeated across source rows, never sum it across rows.

    Include all nine sections, with these exact headings:
    1. Executive diagnosis
    2. Batch lineage and comparability
    3. Multi-batch performance scorecard
    4. Metric-by-metric historical trends
    5. Planned vs actual across batches
    6. Price-point, GSV impact, hidden patterns and likely drivers
    7. Root-cause hypotheses ranked by impact and confidence
    8. Recommended actions
    9. Final business conclusion

    Deterministic evidence (JSON):
    {batch_payload}
    """
                    try:
                        client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
                        model = st.secrets.get("OPENAI_MODEL", "gpt-5.6")
                        response = client.responses.create(
                            model=model,
                            instructions=(
                                "Return a complete executive-ready Batch Analysis in Markdown. "
                                "Include all nine required sections and properly rendered Markdown tables. Include program-fee trends and GSV impact decomposition in section 6 when data supports it. "
                                "Never omit sections; never invent numbers or causal claims."
                            ),
                            input=prompt,
                            max_output_tokens=4500,
                        )
                        generated = (response.output_text or "").strip()
                        required = [
                            "Executive diagnosis", "Batch lineage and comparability", "Multi-batch performance scorecard",
                            "Metric-by-metric historical trends", "Planned vs actual across batches",
                            "Price-point, GSV impact, hidden patterns and likely drivers", "Root-cause hypotheses ranked by impact and confidence",
                            "Recommended actions", "Final business conclusion",
                        ]
                        if generated and all(section.lower() in generated.lower() for section in required):
                            st.session_state.analysis_text = generated
                        else:
                            st.session_state.analysis_text = batch_markdown
                            if generated:
                                st.warning("The generated narrative omitted required sections, so the complete deterministic report is shown instead.")
                    except Exception:
                        st.session_state.analysis_text = batch_markdown
                except Exception as exc:
                    st.session_state.analysis_report = {
                        "found": False, "analysis_type": "Batch Analysis", "message": str(exc)
                    }
                    st.session_state.analysis_text = None
                    st.error(f"Batch analysis failed: {exc}")

        elif not old_batch_code:

            st.warning(
                "Please select an Old Batch for comparison."
            )

        else:

            with st.spinner(
                "Validating source data and generating source-wise diagnosis..."
            ):

                try:

                    # Use the unified raw dataset so missing source values and
                    # spend gaps are preserved for the data-quality checks.
                    source_result = analyze_sources(
                        raw_df,
                        program_code=program_code,
                        previous_batch_code=old_batch_code,
                    )

                    st.session_state.source_analysis_result = source_result
                    st.session_state.analysis_report = {
                        "found": True,
                        "analysis_type": "Source analysis",
                        "program_code": program_code,
                        "previous_batch_code": old_batch_code,
                    }

                    # Send only the deterministic structured results to the LLM;
                    # omit the DataFrame object used for the display table.
                    source_payload = {
                        key: value
                        for key, value in source_result.items()
                        if key != "table"
                    }

                    source_context = json.dumps(
                        source_payload,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )

                    source_report_prompt = f"""
    ROLE: Senior Marketing Performance and Growth Analytics Consultant.

    TASK:
    Write an executive-ready source-wise diagnostic report for selected program
    {program_code}, comparing it with previous batch {old_batch_code}.
    Do NOT include a standalone section titled "Data quality and comparability".
    Mention material data limitations briefly in the relevant section or as a short
    final note only when they affect interpretation.

    AUTHORITATIVE INPUT:
    The deterministic Python source-analysis engine has already validated and
    calculated the attached JSON. Treat its metrics, comparisons, data-quality
    notes, and assumptions as the authoritative numerical evidence. Do not
    recalculate or invent missing metrics. Do not treat unavailable values as zero.
    Do not attribute repeated program-level paid metrics to individual sources.
    Clearly distinguish source-level results from program-level paid metrics.

    ANALYTICAL RULES:
    - Validate data quality and batch comparability internally before interpreting results, but do not create a standalone Data quality and comparability section.
    - Identify strongest and weakest sources using scale, conversion, economics,
      plan attainment, historical momentum, business impact, and data reliability.
    - Diagnose lead qualification, warm-lead-to-application, application-to-
      enrollment, and lead-to-enrollment conversion.
    - Quantify source contributions to changes only where the provided results
      support the calculation. Separate observations from counterfactual estimates.
    - Assess plans only where valid source-level plans are supplied.
    - Do not claim causal attribution from observational data.
    - Every major finding should state evidence, interpretation, impact if
      calculable, confidence (high/medium/low), and missing evidence/assumptions.
    - Recommendations should state issue, evidence, plausible explanation,
      action, success metric, and evaluation method. Do not invent targets,
      budget amounts, expected gains, owners, or deadlines.
    - If the JSON does not contain a required calculation, state the limitation.

    REPORT STRUCTURE — use exactly these eight sections in this order:
    1. Executive diagnosis
    2. Source performance scorecard
    3. Funnel diagnostics
    4. Previous-batch performance bridge
    5. Planned vs actual performance
    6. Paid vs non-paid performance
    7. Prioritized root causes and recommended actions
    8. Final business conclusion

    Planned vs actual performance must compare each source's actual leads,
    applications, enrollments, GSV and spend with its valid plan, showing actual,
    plan, absolute variance and variance percentage in a Markdown table. Also
    include the program-level paid plan vs paid actual comparison when available.
    Do not classify missing plans as underperformance.

    Paid vs non-paid performance must use the deterministic paid_vs_non_paid
    object. Compare current and previous paid vs non-paid leads, enrollments, GSV,
    spend, CAC/CPL and GSV-to-spend efficiency where valid. Include actual vs plan
    for paid and non-paid segments where the supplied plan data supports it. State
    clearly that matching paid fields are not supplied for applications or warm
    leads, so do not invent that split. Do not attribute repeated program-level
    paid metrics to individual source rows. If a split is unavailable due to missing
    spend or inconsistent totals, show N/A and explain briefly.

    Write precisely and commercially. Lead with business implications, use tables
    for comparisons, avoid repetition, and keep facts separate from hypotheses.

    DETERMINISTIC SOURCE-ANALYSIS PACKAGE:
    {source_context}
    """.strip()

                    # Generate this report directly, without the legacy tool-calling
                    # agent wrapper. That wrapper can divert the request into old
                    # program diagnostics and return an incomplete/non-source report.
                    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
                    model = st.secrets.get("OPENAI_MODEL", "gpt-5.6")
                    response = client.responses.create(
                        model=model,
                        instructions=(
                            "You are a senior marketing performance and growth analytics consultant. "
                            "Follow the user's report structure exactly. Return complete Markdown, "
                            "with all eight sections and real Markdown tables. Do not output pipe-delimited "
                            "rows as plain text. Never omit a section. If evidence is unavailable, "
                            "include the section and explicitly state the limitation."
                        ),
                        input=source_report_prompt + "\n\nOUTPUT REQUIREMENTS:\n"
                        "- Include all nine numbered sections, each with a Markdown heading.\n"
                        "- Use Markdown tables for scorecards, bridges, plan comparisons, and priorities.\n"
                        "- Keep each table row and column properly separated with pipes and include a separator row.\n"
                        "- Complete every section; do not stop after the first few sections.\n"
                        "- Use specific calculated values from the JSON, with unavailable values shown as N/A.\n"
                        "- Avoid duplicating the entire input JSON in the report.",
                        max_output_tokens=9000,
                    )
                    answer = (response.output_text or "").strip()

                    # Verify all required sections. If the first response was cut
                    # short, ask the model to finish the missing sections.
                    required_sections = [
                        "Executive diagnosis",
                        "Source performance scorecard",
                        "Funnel diagnostics",
                        "Previous-batch performance bridge",
                        "Planned vs actual performance",
                        "Paid vs non-paid performance",
                        "Prioritized root causes and recommended actions",
                        "Final business conclusion",
                    ]
                    normalized_answer = answer.lower()
                    missing_sections = [
                        title for title in required_sections
                        if title.lower() not in normalized_answer
                    ]
                    if missing_sections:
                        completion = client.responses.create(
                            model=model,
                            instructions=(
                                "Complete an executive-ready source-wise diagnostic report. "
                                "Return only the missing sections as valid Markdown. Use the supplied "
                                "JSON as authoritative evidence; do not invent values or causes. Use Markdown tables."
                            ),
                            input=(
                                "The report started below but omitted these required sections: "
                                + ", ".join(missing_sections)
                                + "\n\nExisting report (do not repeat it):\n" + answer
                                + "\n\nOriginal deterministic source analysis and report requirements:\n"
                                + source_report_prompt
                            ),
                            max_output_tokens=6000,
                        )
                        completion_text = (completion.output_text or "").strip()
                        if completion_text:
                            answer = answer.rstrip() + "\n\n" + completion_text

                    if not answer:
                        answer = format_source_analysis_markdown(source_result)

                    st.session_state.analysis_text = answer

                except Exception as exc:

                    st.session_state.analysis_report = {
                        "found": False,
                        "analysis_type": "Source analysis",
                        "message": str(exc),
                    }
                    st.session_state.analysis_text = None
                    st.session_state.source_analysis_result = None
                    st.error(f"Source analysis failed: {exc}")


    # =========================================================
    # PERFORMANCE CARDS
    # =========================================================

    if program_code and analysis_type not in {"Source analysis", "Batch Analysis", "Overall program analysis"}:

        performance = get_check_tool_performance(
            check_df,
            program_code,
        )


        if performance:

            render_performance_report(
                performance=performance,
                program_code=program_code,
                old_batch_code=old_batch_code,
            )


    # =========================================================
    # SOURCE-WISE HISTORICAL BATCH POPUP
    # =========================================================

    def show_other_batch_source_tables():
        """Show a short evidence-based source diagnosis and table for each selected historical batch."""
        @st.dialog("Source-wise analysis — other selected batches", width="large")
        def _dialog():
            batch_codes = st.session_state.get("source_popup_batches", [])[:3]
            if not batch_codes:
                st.info("No historical batches were selected.")
                return

            st.caption(
                "Each batch includes a short source-level diagnosis followed by its source table. "
                "The current New Batch source table remains in the main report."
            )

            def num_sum(series):
                return pd.to_numeric(series, errors="coerce").sum(min_count=1)

            def ratio(numerator, denominator):
                if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
                    return None
                return numerator / denominator * 100

            def fmt_pct(value):
                return f"{value:.2f}%" if value is not None and pd.notna(value) else "N/A"

            def fmt_money(value):
                return f"₹{value:,.2f}" if value is not None and pd.notna(value) else "N/A"

            for batch_code in batch_codes:
                batch_rows = raw_df[
                    raw_df["program_code"].astype(str).str.strip().eq(str(batch_code).strip())
                ].copy()
                st.markdown(f"### {batch_code}")

                if batch_rows.empty:
                    st.info(f"No source-level rows were found for {batch_code}.")
                    continue
                if "source_created" not in batch_rows.columns:
                    st.warning("Source column `source_created` is not available in this dataset.")
                    continue

                records = []
                for source, group in batch_rows.groupby("source_created", dropna=False):
                    leads = num_sum(group["leads"]) if "leads" in group else None
                    warm = num_sum(group["warm_leads"]) if "warm_leads" in group else None
                    apps = num_sum(group["applications"]) if "applications" in group else None
                    enrollments = num_sum(group["enrollments"]) if "enrollments" in group else None
                    spend = num_sum(group["spends"]) if "spends" in group else None
                    records.append({
                        "Source": str(source) if pd.notna(source) else "Unknown",
                        "Leads": leads,
                        "Warm leads": warm,
                        "Applications": apps,
                        "Enrollments": enrollments,
                        "L2W": ratio(warm, leads),
                        "L2A": ratio(apps, leads),
                        "W2A": ratio(apps, warm),
                        "L2E": ratio(enrollments, leads),
                        "A2E": ratio(enrollments, apps),
                        "Observed spend": spend,
                        "CPL": spend / leads if pd.notna(spend) and pd.notna(leads) and leads else None,
                        "CAC": spend / enrollments if pd.notna(spend) and pd.notna(enrollments) and enrollments else None,
                    })

                table = pd.DataFrame(records)
                if table.empty:
                    st.info(f"No source rows are available for {batch_code}.")
                    continue

                # Calculate metrics deterministically in Python. Only the 2-3 line
                # narrative below is generated by the LLM and cached per batch/data version.
                total_leads = num_sum(table["Leads"])
                total_warm = num_sum(table["Warm leads"])
                total_apps = num_sum(table["Applications"])
                total_enrollments = num_sum(table["Enrollments"])
                total_spend = num_sum(table["Observed spend"])
                overall_l2a = ratio(total_apps, total_leads)
                overall_l2e = ratio(total_enrollments, total_leads)
                overall_w2a = ratio(total_apps, total_warm)
                spend_coverage = int(table["Observed spend"].notna().sum())
                source_count = len(table)
                # Contribution and impact calculations are deterministic Python outputs.
                for metric_col, share_col in [("Leads", "Lead share"), ("Applications", "Application share"), ("Enrollments", "Enrollment share")]:
                    denom = num_sum(table[metric_col])
                    table[share_col] = (table[metric_col] / denom * 100) if pd.notna(denom) and denom != 0 else None
                min_leads_for_rank = max(10.0, (float(total_leads) if pd.notna(total_leads) else 0.0) * 0.03)
                table["Ranking eligible"] = table["Leads"].ge(min_leads_for_rank)
                benchmark_l2e = (total_enrollments / total_leads) if pd.notna(total_enrollments) and pd.notna(total_leads) and total_leads else None
                table["Expected enrolments at program L2E"] = table["Leads"] * benchmark_l2e if benchmark_l2e is not None else None
                table["Enrolment gap vs benchmark"] = (table["Expected enrolments at program L2E"] - table["Enrollments"]).clip(lower=0) if benchmark_l2e is not None else None
                total_positive_gap = table["Enrolment gap vs benchmark"].sum(min_count=1)
                table["Share of estimated gap"] = table["Enrolment gap vs benchmark"] / total_positive_gap * 100 if pd.notna(total_positive_gap) and total_positive_gap > 0 else None
                table["Impact priority"] = table["Enrolment gap vs benchmark"].apply(lambda x: "High" if pd.notna(x) and x >= 2 else ("Medium" if pd.notna(x) and x >= 0.5 else ("Low" if pd.notna(x) else "N/A")))
                table.loc[~table["Ranking eligible"], "Impact priority"] = "Not ranked (low volume)"
                table["Spend coverage"] = table["Observed spend"].apply(lambda x: "Available" if pd.notna(x) else "Missing")
                program_rates = {"L2W": ratio(total_warm, total_leads), "L2A": overall_l2a, "W2A": overall_w2a,
                                 "A2E": ratio(total_enrollments, total_apps)}
                def weakest_stage(row):
                    gaps = []
                    for stage, col, denominator in [("L2W", "L2W", "Leads"), ("W2A", "W2A", "Warm leads"), ("A2E", "A2E", "Applications")]:
                        own = row.get(col)
                        benchmark = program_rates.get(stage)
                        if pd.notna(own) and benchmark is not None:
                            gaps.append((stage, float(own) - float(benchmark)))
                    return min(gaps, key=lambda item: item[1])[0] if gaps else "N/A"
                table["Weakest stage vs program"] = table.apply(weakest_stage, axis=1)

                lead_source = table.loc[table["Leads"].fillna(0).idxmax()] if source_count else None
                enrollment_source = table.loc[table["Enrollments"].fillna(0).idxmax()] if source_count else None
                l2a_candidates = table[table["Leads"].fillna(0) >= max(10, total_leads * 0.03)]
                weakest_l2a = l2a_candidates.loc[l2a_candidates["L2A"].idxmin()] if not l2a_candidates.empty and l2a_candidates["L2A"].notna().any() else None
                best_l2a = l2a_candidates.loc[l2a_candidates["L2A"].idxmax()] if not l2a_candidates.empty and l2a_candidates["L2A"].notna().any() else None

                # Prepare compact evidence from Python-computed metrics. The LLM is
                # explicitly limited to a 2-3 sentence interpretation; it must not
                # recalculate or invent values.
                source_evidence = []
                for _, row in table.iterrows():
                    source_evidence.append({
                        "source": row["Source"],
                        "leads": None if pd.isna(row["Leads"]) else int(row["Leads"]),
                        "warm_leads": None if pd.isna(row["Warm leads"]) else int(row["Warm leads"]),
                        "applications": None if pd.isna(row["Applications"]) else int(row["Applications"]),
                        "enrollments": None if pd.isna(row["Enrollments"]) else int(row["Enrollments"]),
                        "L2W_pct": None if pd.isna(row["L2W"]) else round(float(row["L2W"]), 2),
                        "L2A_pct": None if pd.isna(row["L2A"]) else round(float(row["L2A"]), 2),
                        "W2A_pct": None if pd.isna(row["W2A"]) else round(float(row["W2A"]), 2),
                        "L2E_pct": None if pd.isna(row["L2E"]) else round(float(row["L2E"]), 2),
                        "A2E_pct": None if pd.isna(row["A2E"]) else round(float(row["A2E"]), 2),
                        "observed_spend": None if pd.isna(row["Observed spend"]) else round(float(row["Observed spend"]), 2),
                        "CPL": None if pd.isna(row["CPL"]) else round(float(row["CPL"]), 2),
                        "CAC": None if pd.isna(row["CAC"]) else round(float(row["CAC"]), 2),
                        "lead_share_pct": None if pd.isna(row["Lead share"]) else round(float(row["Lead share"]), 2),
                        "application_share_pct": None if pd.isna(row["Application share"]) else round(float(row["Application share"]), 2),
                        "enrollment_share_pct": None if pd.isna(row["Enrollment share"]) else round(float(row["Enrollment share"]), 2),
                        "weakest_stage_vs_program": row["Weakest stage vs program"],
                        "estimated_enrollment_gap_vs_program_L2E": None if pd.isna(row["Enrolment gap vs benchmark"]) else round(float(row["Enrolment gap vs benchmark"]), 2),
                        "impact_priority": row["Impact priority"],
                        "spend_coverage": row["Spend coverage"],
                    })

                narrative_key = make_cache_key(
                    program_code=str(batch_code),
                    primary_data_path=APP_DIR / "data" / "Program Batch Data.csv",
                    advisor_data_path=APP_DIR / "data" / "Advisor Mix.csv",
                    prompt_version="source-wise-batch-narrative-v2-impact-prioritization",
                    selected_old_batches=[],
                )
                narrative = None
                try:
                    with get_process_lock(narrative_key):
                        cached_narrative = get_cached_report(narrative_key)
                        if cached_narrative and cached_narrative.get("report"):
                            narrative = str(cached_narrative["report"]).strip()
                        else:
                            from openai import OpenAI
                            import json as _json

                            client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
                            model = st.secrets.get("OPENAI_MODEL", "gpt-5.6")
                            payload = {
                                "batch": str(batch_code),
                                "totals": {
                                    "leads": None if pd.isna(total_leads) else int(total_leads),
                                    "warm_leads": None if pd.isna(total_warm) else int(total_warm),
                                    "applications": None if pd.isna(total_apps) else int(total_apps),
                                    "enrollments": None if pd.isna(total_enrollments) else int(total_enrollments),
                                    "L2W_pct": None if pd.isna(ratio(total_warm, total_leads)) else round(ratio(total_warm, total_leads), 2),
                                    "L2A_pct": None if pd.isna(overall_l2a) else round(overall_l2a, 2),
                                    "W2A_pct": None if pd.isna(overall_w2a) else round(overall_w2a, 2),
                                    "L2E_pct": None if pd.isna(overall_l2e) else round(overall_l2e, 2),
                                    "observed_spend_sum_of_available_sources": None if pd.isna(total_spend) else round(float(total_spend), 2),
                                    "sources_with_spend": spend_coverage,
                                    "source_count": source_count,
                                    "spend_coverage_pct": round(spend_coverage / source_count * 100, 2) if source_count else None,
                                    "impact_method": "max(0, source leads × program blended L2E − source enrollments); counterfactual prioritization only",
                                },
                                "source_metrics": source_evidence,
                            }
                            response = client.responses.create(
                                model=model,
                                instructions=(
                                    "You are a senior marketing performance analyst. Write exactly 2-3 concise "
                                    "sentences for the source-wise root-cause analysis of this batch. Use only the "
                                    "provided computed evidence. Identify meaningful source-level strengths and "
                                    "weaknesses, contribution shares, weakest funnel stages, impact priorities, and spend-data limitations "
                                    "where relevant. Prioritize sources by estimated enrollment gap rather than lowest rate alone. "
                                    "Explain that benchmark gaps are counterfactual, not causal or guaranteed recoverable. Cite specific source names and numbers from the payload. "
                                    "Do not recalculate metrics, invent targets, claim causes not demonstrated by "
                                    "the data, or imply missing spend is zero. Distinguish observations from hypotheses. "
                                    "Return only the 2-3 sentence paragraph, no heading or bullets."
                                ),
                                input=_json.dumps(payload, ensure_ascii=False),
                            )
                            narrative = (getattr(response, "output_text", "") or "").strip()
                            if narrative:
                                put_cached_report(
                                    narrative_key,
                                    narrative,
                                    metadata={
                                        "analysis_type": "Source-wise batch narrative",
                                        "program_code": str(batch_code),
                                        "prompt_version": "source-wise-batch-narrative-v2-impact-prioritization",
                                    },
                                )
                except Exception:
                    # The table remains available if the LLM/cache service is unavailable.
                    narrative = None

                if narrative:
                    st.markdown(narrative)
                else:
                    st.info(
                        "A batch-specific LLM narrative is temporarily unavailable. "
                        "The source metrics below are still calculated directly from the data."
                    )

                table = table.sort_values("Enrolment gap vs benchmark", ascending=False, na_position="last")
                for column in ["L2W", "L2A", "W2A", "L2E", "A2E"]:
                    table[column] = table[column].map(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")
                for column in ["Observed spend", "CPL", "CAC"]:
                    table[column] = table[column].map(lambda x: f"₹{x:,.2f}" if pd.notna(x) else "N/A")
                for column in ["Lead share", "Application share", "Enrollment share", "Share of estimated gap"]:
                    table[column] = table[column].map(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")
                for column in ["Expected enrolments at program L2E", "Enrolment gap vs benchmark"]:
                    table[column] = table[column].map(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
                for column in ["Leads", "Warm leads", "Applications", "Enrollments"]:
                    table[column] = table[column].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")
                st.dataframe(table, width="stretch", hide_index=True)

        _dialog()


    # =========================================================
    # AI BUSINESS DIAGNOSIS
    # =========================================================

    if st.session_state.analysis_text:

        render_ai_diagnosis(
            st.session_state.analysis_text
        )

        # Download the already-generated report; no new LLM request is made.
        _pdf_program_code = (
            st.session_state.get("plan_actual_program_code")
            or st.session_state.get("selected_program")
            or "program_analysis"
        )
        _pdf_source_choice = st.session_state.get("plan_actual_output_source_filter", "All")
        try:
            _pdf_bytes = build_program_analysis_pdf(
                st.session_state.analysis_text,
                str(_pdf_program_code),
                _pdf_source_choice,
            )
            _safe_pdf_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(_pdf_program_code)).strip("_") or "program_analysis"
            st.download_button(
                label="⬇ Download PDF Report",
                data=_pdf_bytes,
                file_name=f"{_safe_pdf_name}_performance_report.pdf",
                mime="application/pdf",
                type="primary",
                key="download_generated_program_analysis_pdf",
                width="content",
                help="Downloads the analysis currently displayed, including the selected Plan vs Actual source filter.",
            )
        except Exception as _pdf_exc:
            st.warning(f"Unable to prepare the PDF report: {_pdf_exc}")

elif selected_page == "Optimal Launch Metrics":
    # =========================================================
    # OPTIMAL LAUNCH METRICS — DEDICATED THIRD PAGE
    # =========================================================
    st.markdown("## Optimal Launch Metrics")
    st.caption("Build a next-batch plan using historical program performance, peer benchmarks and market intelligence.")

    _olm_data_path = APP_DIR / "data" / "Category Analysis Data.csv"
    if not _olm_data_path.exists():
        st.error("Optimal Launch Metrics data file not found. Add `data/Category Analysis Data.csv` to the repository.")
        st.stop()

    @st.cache_data
    def load_optimal_launch_data(path: str):
        return normalize_source_columns(pd.read_csv(path, low_memory=False))

    try:
        _olm_startup_data = st.session_state.get("startup_preloaded_data")
        _olm_raw_df = (
            _olm_startup_data.get("category", pd.DataFrame())
            if isinstance(_olm_startup_data, dict)
            else pd.DataFrame()
        )
        if _olm_raw_df.empty:
            _olm_raw_df = load_optimal_launch_data(str(_olm_data_path))

        render_optimal_launch_metrics(
            st=st,
            raw_df=_olm_raw_df,
            selected_code=st.session_state.get("selected_program", "") or "",
        )
    except Exception as _olm_exc:
        st.error(f"Unable to load Optimal Launch Metrics: {_olm_exc}")


elif selected_page == "How It Works":
    # =========================================================
    # HOW IT WORKS — OPENED FROM THE HEADER SHORTCUT ONLY
    # =========================================================
    if st.button("← Back to analysis", key="back_from_how_it_works"):
        st.session_state["show_how_it_works"] = False
        st.rerun()

    render_html("""
    <style>
      .how-hero{padding:28px 30px;border:1px solid rgba(125,165,255,.35);border-radius:22px;background:linear-gradient(120deg,rgba(15,39,105,.94),rgba(20,27,83,.94));box-shadow:0 16px 50px rgba(0,0,0,.18);margin:8px 0 22px}
      .how-kicker{font-size:12px;letter-spacing:2px;font-weight:800;color:#8fbaff;text-transform:uppercase}
      .how-hero h1{font-size:30px;line-height:1.15;margin:10px 0;color:#f7f9ff}
      .how-hero p{font-size:16px;color:#d1dcff;margin:0;max-width:900px}
      .how-section{margin:26px 0 12px;color:#f4f7ff;font-size:22px;font-weight:800}
      .how-sub{color:#b9caff;margin:-4px 0 16px;font-size:14px}
      .how-flow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;align-items:stretch;margin:14px 0 18px}
      .how-node{position:relative;padding:17px 14px;border:1px solid rgba(151,184,255,.32);border-radius:15px;background:linear-gradient(145deg,rgba(29,62,139,.72),rgba(13,31,86,.86));min-height:138px}
      .how-node .num{display:inline-flex;width:27px;height:27px;align-items:center;justify-content:center;border-radius:50%;background:rgba(89,145,255,.22);color:#b9d2ff;font-weight:800;font-size:12px;margin-bottom:9px}
      .how-node b{display:block;color:#fff;font-size:15px;margin-bottom:7px}
      .how-node span{display:block;color:#c4d2f7;font-size:12px;line-height:1.5}
      .how-node:not(:last-child):after{content:'→';position:absolute;right:-12px;top:48%;z-index:2;color:#82b5ff;font-size:20px;font-weight:800}
      .how-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;margin:14px 0}
      .how-card{padding:18px;border:1px solid rgba(151,184,255,.27);border-radius:15px;background:rgba(10,28,82,.72)}
      .how-card h3{font-size:16px;color:#fff;margin:0 0 8px}
      .how-card p,.how-card li{font-size:13px;line-height:1.55;color:#cbd7fa}
      .how-card ul{padding-left:18px;margin:8px 0 0}
      .how-pill{display:inline-block;padding:4px 9px;border:1px solid rgba(132,177,255,.35);border-radius:999px;color:#a9caff;font-size:11px;font-weight:700;margin-bottom:9px}
      .how-note{padding:14px 17px;border-left:3px solid #65a2ff;border-radius:9px;background:rgba(30,68,145,.3);color:#d6e2ff;font-size:13px;line-height:1.55;margin:14px 0}
      .how-formula{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#eaf1ff;background:rgba(4,15,49,.55);border:1px solid rgba(132,177,255,.2);padding:9px 11px;border-radius:9px;font-size:12px;margin:7px 0;overflow-wrap:anywhere}
      @media(max-width:900px){.how-flow{grid-template-columns:1fr 1fr}.how-node:not(:last-child):after{display:none}.how-grid{grid-template-columns:1fr}}
      @media(max-width:560px){.how-flow{grid-template-columns:1fr}.how-hero h1{font-size:24px}}
    </style>
    <div class="how-hero">
      <div class="how-kicker">TimesPro · Business Intelligence</div>
      <h1>How the Analysis Agent Works</h1>
      <p>A plain-language guide to how data is prepared, performance is measured, AI insights are generated, and Optimal Launch Metrics builds the next-batch plan.</p>
    </div>
    """)

    st.markdown("### 1. End-to-end analysis flow")
    st.caption("The same evidence pipeline supports the generated program diagnosis and its supporting analysis sections.")
    render_html("""
    <div class="how-flow">
      <div class="how-node"><div class="num">01</div><b>Load source data</b><span>Read program, batch, category, plan, spend and source records from the data files.</span></div>
      <div class="how-node"><div class="num">02</div><b>Prepare & validate</b><span>Normalize column names, dates and numeric fields; check required fields and preserve missing values.</span></div>
      <div class="how-node"><div class="num">03</div><b>Calculate metrics</b><span>Aggregate volumes, calculate funnel rates, GSV, spend, CPL, CAC and plan attainment.</span></div>
      <div class="how-node"><div class="num">04</div><b>Compare evidence</b><span>Compare historical batches, source groups, funnel stages and available plan benchmarks.</span></div>
      <div class="how-node"><div class="num">05</div><b>Generate diagnosis</b><span>Pass structured evidence to the AI to explain what changed, why it matters and what to do next.</span></div>
    </div>
    <div class="how-note"><b>Important:</b> The AI is expected to interpret calculated evidence, not invent missing numbers. Where data is unavailable or a denominator is zero, the metric should be shown as unavailable rather than treated as zero.</div>
    """)

    st.markdown("### 2. What goes into the program diagnosis")
    st.caption("The executive summary should consider the full program picture, not just the currently selected Plan vs Actual source view.")
    render_html("""
    <div class="how-grid">
      <div class="how-card"><span class="how-pill">PLAN DELIVERY</span><h3>Plan vs Actual</h3><p>Checks whether leads, applications, enrollments, spend and GSV are above or below their recorded plan.</p><div class="how-formula">Plan attainment = Actual ÷ Planned × 100</div></div>
      <div class="how-card"><span class="how-pill">CHANNEL QUALITY</span><h3>Paid vs Non-Paid</h3><p>Paid includes Google, Facebook, LinkedIn and Affiliate. All remaining source values are grouped as Non-Paid.</p><p>Compares each group's lead share, enrollment share and L2E to reveal whether lead volume is converting efficiently.</p></div>
      <div class="how-card"><span class="how-pill">HISTORICAL CONTEXT</span><h3>Batch comparison</h3><p>Compares the selected batch with selected historical batches across volume, conversion, GSV, spend and unit economics.</p></div>
      <div class="how-card"><span class="how-pill">FUNNEL DIAGNOSTICS</span><h3>Conversion stages</h3><p>Identifies where prospects are dropping between lead, warm lead, application and enrollment.</p><div class="how-formula">L2E = Enrollments ÷ Leads × 100</div></div>
      <div class="how-card"><span class="how-pill">COST & VALUE</span><h3>Acquisition efficiency</h3><p>Uses CPL and CAC alongside spend and GSV to distinguish high volume from commercially efficient growth.</p><div class="how-formula">CPL = Spend ÷ Leads · CAC = Spend ÷ Enrollments</div></div>
      <div class="how-card"><span class="how-pill">SOURCE DIAGNOSIS</span><h3>Channel-level issues</h3><p>Highlights sources with high lead share but low enrollment contribution, weak funnel stages or a large benchmark gap.</p></div>
    </div>
    <div class="how-note"><b>Executive summary rule:</b> The overall diagnosis should use All-source results plus Paid/Non-Paid and historical evidence. The All / Paid / Non-Paid dropdown changes only the Plan vs Actual section; it should not change the full-program executive verdict.</div>
    """)

    st.markdown("### 3. Optimal Launch Metrics — how the next-batch plan is built")
    st.caption("Optimal Launch Metrics combines the selected program's current baseline with business-wide historical learning and peer benchmarks.")
    render_html("""
    <div class="how-flow">
      <div class="how-node"><div class="num">01</div><b>Consolidate batches</b><span>Category Analysis data is consolidated to one record per program_code to create the business-wide learning table.</span></div>
      <div class="how-node"><div class="num">02</div><b>Score performance</b><span>Historical batches are ranked using enrollments, L2E, GSV, CAC and lead volume with adjustable weights.</span></div>
      <div class="how-node"><div class="num">03</div><b>Learn target metrics</b><span>Random Forest models estimate funnel and unit-economics targets when enough reliable records exist.</span></div>
      <div class="how-node"><div class="num">04</div><b>Build peer targets</b><span>Category, vertical and overall-business benchmarks provide a fallback or blend with model predictions.</span></div>
      <div class="how-node"><div class="num">05</div><b>Forecast 3 years</b><span>Targets converge gradually from the selected batch baseline into annual and monthly operating plans.</span></div>
    </div>
    <div class="how-grid">
      <div class="how-card"><span class="how-pill">PERFORMANCE SCORE</span><h3>Weighted ranking</h3><ul><li>Enrollments: 25%</li><li>L2E conversion: 25%</li><li>GSV: 20%</li><li>CAC efficiency: 15% (lower is better)</li><li>Lead volume: 15%</li></ul><p>Each measure is converted to a percentile rank. Available weights are normalized if a metric is missing.</p></div>
      <div class="how-card"><span class="how-pill">MODEL TRAINING</span><h3>Random Forest</h3><p>Uses consolidated business batches, normally screened at 500+ leads. It prefers Best/Medium cohorts and falls back to the reliable population when the preferred sample is too small.</p><p>Separate models estimate funnel rates, GSV per enrollment and cost metrics when target-specific sample requirements are met.</p></div>
      <div class="how-card"><span class="how-pill">PEER BENCHMARK</span><h3>Comparable programs</h3><p>Benchmarks use same vertical + category peers first, then vertical peers and overall business. Sources are included only when minimum sample sizes are met; available weights are renormalized.</p><p>Model and peer estimates are blended when both are available; otherwise the available source is used.</p></div>
    </div>
    <div class="how-grid">
      <div class="how-card"><span class="how-pill">FORECAST LOGIC</span><h3>Gradual target convergence</h3><p>The current batch is the baseline. Targets close part of the gap over three years rather than assuming instant achievement.</p><div class="how-formula">Forecast rate = Current rate + (Target − Current rate) × convergence</div><p>Convergence assumptions: Year 1 = 30%, Year 2 = 55%, Year 3 = 75%.</p></div>
      <div class="how-card"><span class="how-pill">LEAD GROWTH</span><h3>Historical + market signal</h3><p>Historical sibling-batch growth is the base. Optional India market intelligence can adjust the lead-growth assumption only; it does not retrain the model or change peer selection.</p><div class="how-formula">Adjusted growth = Historical growth × (1 − w) + Market growth × w</div></div>
      <div class="how-card"><span class="how-pill">OPERATING OUTPUT</span><h3>Annual and monthly plan</h3><p>Forecast leads, warm leads, applications, enrollments, GSV and spend. Annual totals are divided by 12 for monthly pacing targets; this is a planning guide, not a seasonality model.</p></div>
    </div>
    <div class="how-note"><b>How to interpret it:</b> Optimal Launch Metrics is a model-assisted planning scenario, not a guaranteed forecast or a causal model. Its reliability depends on source data quality, sample size and the comparability of historical batches.</div>
    """)

    st.markdown("### 4. Category Analysis — what it evaluates")
    render_html("""
    <div class="how-grid">
      <div class="how-card"><h3>Category mix</h3><p>Shows how program batches or performance volume are distributed across categories and verticals.</p></div>
      <div class="how-card"><h3>Funnel by category</h3><p>Recalculates leads, warm leads, applications, enrollments and conversion rates for the selected category.</p></div>
      <div class="how-card"><h3>Good vs weak batches</h3><p>Uses eligible batches with at least 30 leads and valid L2E. Eligible batches are ranked by L2E; the top and bottom quartiles are compared, with the middle group kept separate.</p></div>
    </div>
    """)

    st.markdown("### 5. How to read the outputs")
    render_html("""
    <div class="how-grid">
      <div class="how-card"><h3>Percentage (%)</h3><p>A relative rate or share, such as L2E or plan attainment.</p></div>
      <div class="how-card"><h3>Percentage points (pp)</h3><p>The arithmetic difference between two percentages. Example: 1.50% − 1.20% = +0.30pp.</p></div>
      <div class="how-card"><h3>N/A</h3><p>The value is missing, unavailable or cannot be calculated safely. It is not automatically interpreted as zero.</p></div>
    </div>
    """)

else:
    from category_analysis import render_category_analysis

    category_data_path = APP_DIR / "data" / "Category Analysis Data.csv"
    if not category_data_path.exists():
        st.error(
            "Category Analysis data file not found. Add "
            "`data/Category Analysis Data.csv` to the repository."
        )
        st.stop()

    @st.cache_data
    def load_category_data(path: str):
        return normalize_source_columns(pd.read_csv(path, low_memory=False))

    try:
        _startup_data = st.session_state.get("startup_preloaded_data")
        category_raw_df = (
            _startup_data.get("category", pd.DataFrame())
            if isinstance(_startup_data, dict)
            else load_category_data(str(category_data_path))
        )
        render_category_analysis(st, category_raw_df)
    except Exception as exc:
        st.error(f"Unable to load or render Category Analysis: {exc}")


# =========================================================
# APP-WIDE CHAT — AVAILABLE ON EVERY ANALYSIS PAGE
# =========================================================

render_html(
    """
    <div class="chat-shell">
        <div class="chat-heading">Chat with Agent</div>
        <div class="chat-description">
            Ask questions across all uploaded data, Program Analysis, Category Analysis,
            Optimal Launch Metrics, source and batch diagnostics, launch forecasts, market intelligence and
            previously generated reports. The assistant retrieves relevant evidence
            from every supported file in the data folder.
        </div>
    </div>
    """
)

# Persist one conversation across page switches and include previously generated
# analysis artifacts from all pages in every request.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for _message in st.session_state.chat_history[-24:]:
    with st.chat_message(_message.get("role", "assistant")):
        st.markdown(_message.get("content", ""))

_app_wide_question = st.chat_input(
    "Ask anything about programs, categories, fees, spend, sources, batches or forecasts...",
    key="app_wide_agent_chat_input",
)

if _app_wide_question:
    st.session_state.chat_history.append({"role": "user", "content": _app_wide_question})
    with st.chat_message("user"):
        st.markdown(_app_wide_question)

    _primary_data_path = APP_DIR / "data" / "Program Batch Data.csv"
    if not _primary_data_path.exists():
        _primary_data_path = APP_DIR / "data" / "Category Analysis Data.csv"

    try:
        _chat_df = pd.read_csv(_primary_data_path, low_memory=False) if _primary_data_path.exists() else pd.DataFrame()
        _chat_df = normalize_source_columns(_chat_df)
        _chat_df = apply_paid_non_paid_filter(_chat_df, selected_source_filter)
    except Exception:
        _chat_df = pd.DataFrame()

    _selected_code_for_chat = st.session_state.get("selected_program")
    _extra_context = build_universal_chat_context(
        data_dir=APP_DIR / "data",
        question=_app_wide_question,
        session_state=st.session_state,
        selected_program_code=_selected_code_for_chat,
    )

    with st.chat_message("assistant"):
        with st.spinner("Searching uploaded datasets and generated analyses..."):
            try:
                _answer = ask_agent(
                    question=_app_wide_question,
                    df=_chat_df,
                    program_code=None,
                    old_batch_code=None,
                    check_df=None,
                    chat_history=st.session_state.chat_history[:-1][-12:],
                    extra_context=_extra_context,
                )
            except Exception as _exc:
                _answer = (
                    f"I couldn't complete that investigation: `{_exc}`\n\n"
                    "Please verify the OpenAI API configuration. The page analyses and source files remain available."
                )
        st.markdown(_answer)

    st.session_state.chat_history.append({"role": "assistant", "content": _answer})
    st.session_state.chat_history = st.session_state.chat_history[-24:]


# Final theme override: force BaseWeb controls and expanders to use the app theme.
# Kept at EOF so it wins over earlier component-specific styling.
_tp_dark = bool(st.session_state.get("dark_mode", False))
_tp_control_bg = "rgba(28, 48, 91, 0.78)" if _tp_dark else "rgba(255, 255, 255, 0.82)"
_tp_control_hover = "rgba(48, 72, 125, 0.88)" if _tp_dark else "rgba(239, 245, 255, 0.96)"
_tp_menu_bg = "#10234A" if _tp_dark else "#FFFFFF"
_tp_border = INPUT_BORDER
_tp_text = TEXT
_tp_muted = TEXT_SECONDARY
st.markdown(
    f"""
    <style>
    /* Select and multiselect surfaces (including nested BaseWeb wrappers) */
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"],
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"],
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"],
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"] [role="combobox"] {{
      background: {_tp_control_bg} !important;
      background-color: {_tp_control_bg} !important;
      color: {_tp_text} !important;
      border-color: {_tp_border} !important;
      -webkit-text-fill-color: {_tp_text} !important;
    }}
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"]:hover,
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"]:hover {{
      background: {_tp_control_hover} !important;
      background-color: {_tp_control_hover} !important;
    }}
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"] span,
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"] input {{
      color: {_tp_text} !important;
      -webkit-text-fill-color: {_tp_text} !important;
    }}
    html body [data-testid="stApp"] [data-testid="stSelectbox"] [data-baseweb="select"] [class*="placeholder"],
    html body [data-testid="stApp"] [data-testid="stMultiSelect"] [data-baseweb="select"] [class*="placeholder"] {{
      color: {_tp_muted} !important;
      -webkit-text-fill-color: {_tp_muted} !important;
    }}

    /* Expander header and body */
    html body [data-testid="stApp"] [data-testid="stExpander"] > details,
    html body [data-testid="stApp"] [data-testid="stExpander"] > details > summary,
    html body [data-testid="stApp"] [data-testid="stExpander"] > details > div {{
      background: {_tp_control_bg} !important;
      background-color: {_tp_control_bg} !important;
      color: {_tp_text} !important;
      border-color: {_tp_border} !important;
    }}
    html body [data-testid="stApp"] [data-testid="stExpander"] summary *,
    html body [data-testid="stApp"] [data-testid="stExpander"] summary svg {{
      color: {_tp_text} !important;
      fill: currentColor !important;
    }}

    /* Menus are rendered in a portal outside the app root */
    html body [data-baseweb="popover"],
    html body [data-baseweb="popover"] > div,
    html body [data-baseweb="menu"],
    html body [role="listbox"] {{
      background: {_tp_menu_bg} !important;
      background-color: {_tp_menu_bg} !important;
      color: {_tp_text} !important;
      border-color: {_tp_border} !important;
    }}
    html body [data-baseweb="popover"] [role="option"],
    html body [data-baseweb="menu"] [role="option"],
    html body [role="listbox"] [role="option"] {{
      color: {_tp_text} !important;
      -webkit-text-fill-color: {_tp_text} !important;
    }}
    html body [data-baseweb="popover"] [role="option"]:hover,
    html body [data-baseweb="menu"] [role="option"]:hover,
    html body [role="listbox"] [role="option"]:hover {{
      background-color: {_tp_control_hover} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LIQUID GLASS VISUAL REDESIGN (CSS-only abstract wallpaper)
# =========================================================
_tp_dark_glass = bool(st.session_state.get("dark_mode", True))
_tp_ink = "#F5F8FF" if _tp_dark_glass else "#10234B"
_tp_muted_ink = "rgba(222,232,255,.72)" if _tp_dark_glass else "rgba(35,57,99,.72)"
_tp_glass = "rgba(17, 31, 67, .42)" if _tp_dark_glass else "rgba(255,255,255,.43)"
_tp_glass_strong = "rgba(15, 28, 61, .62)" if _tp_dark_glass else "rgba(255,255,255,.67)"
_tp_glass_border = "rgba(211,226,255,.24)" if _tp_dark_glass else "rgba(255,255,255,.68)"
_tp_field = "rgba(8, 19, 47, .42)" if _tp_dark_glass else "rgba(255,255,255,.58)"
_tp_field_hover = "rgba(29, 54, 105, .55)" if _tp_dark_glass else "rgba(255,255,255,.82)"
_tp_menu = "#14264B" if _tp_dark_glass else "#F8FAFF"
_tp_shadow = "rgba(0,0,0,.22)" if _tp_dark_glass else "rgba(48,74,130,.13)"
st.markdown(f"""
<style>
/* New animated wallpaper: no repository image assets are used. */
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {{
  background: transparent !important;
}}
[data-testid="stAppViewContainer"] {{
  isolation: isolate !important;
  position: relative !important;
}}
[data-testid="stAppViewContainer"]::before {{
  content: ""; position: fixed; inset: -18%; z-index: -2; pointer-events: none;
  background:
    radial-gradient(ellipse 38% 42% at 13% 18%, {'rgba(34,105,255,.34)' if _tp_dark_glass else 'rgba(73,143,255,.42)'}, transparent 72%),
    radial-gradient(ellipse 34% 40% at 86% 14%, {'rgba(174,75,255,.30)' if _tp_dark_glass else 'rgba(241,133,211,.35)'}, transparent 72%),
    radial-gradient(ellipse 42% 40% at 75% 86%, {'rgba(32,190,218,.22)' if _tp_dark_glass else 'rgba(110,205,235,.30)'}, transparent 72%),
    radial-gradient(ellipse 38% 46% at 22% 88%, {'rgba(35,77,190,.34)' if _tp_dark_glass else 'rgba(91,120,240,.26)'}, transparent 72%),
    {'linear-gradient(135deg,#071329 0%,#101d3b 48%,#17152f 100%)' if _tp_dark_glass else 'linear-gradient(135deg,#dceaff 0%,#f0edff 48%,#fbe7f2 100%)'};
  background-size: 145% 145%; animation: tpLiquidDrift 28s ease-in-out infinite alternate;
  transform: translate3d(0,0,0);
}}
[data-testid="stAppViewContainer"]::after {{
  content: ""; position: fixed; inset: -25%; z-index: -1; pointer-events: none;
  opacity: {'0.48' if _tp_dark_glass else '0.34'};
  background:
    radial-gradient(circle at 18% 28%, rgba(111,190,255,.72) 0 1.4px, transparent 3px),
    radial-gradient(circle at 38% 62%, rgba(180,145,255,.78) 0 1.5px, transparent 3px),
    radial-gradient(circle at 62% 34%, rgba(115,220,255,.72) 0 1.4px, transparent 3px),
    radial-gradient(circle at 82% 70%, rgba(255,155,220,.72) 0 1.5px, transparent 3px),
    radial-gradient(ellipse 24% 17% at 35% 30%, rgba(255,255,255,.30), transparent 75%),
    radial-gradient(ellipse 20% 14% at 68% 62%, rgba(255,255,255,.24), transparent 75%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='520' height='360' viewBox='0 0 520 360'%3E%3Cg fill='none' stroke='%239acaff' stroke-opacity='.42' stroke-width='1.25'%3E%3Cpath d='M25 70 Q105 10 180 95 T335 75 T500 120 M15 250 Q100 170 190 245 T360 220 T510 280 M80 10 Q125 100 220 145 T410 330 M450 10 Q365 100 300 170 T80 340 M25 70 L180 95 L335 75 L500 120 M15 250 L190 245 L360 220 L510 280 M180 95 L190 245 M335 75 L360 220 M220 145 L300 170'/%3E%3C/g%3E%3Cg fill='%23c6e4ff' fill-opacity='.75'%3E%3Ccircle cx='25' cy='70' r='3'/%3E%3Ccircle cx='180' cy='95' r='3.5'/%3E%3Ccircle cx='335' cy='75' r='3'/%3E%3Ccircle cx='500' cy='120' r='3'/%3E%3Ccircle cx='15' cy='250' r='3'/%3E%3Ccircle cx='190' cy='245' r='3.5'/%3E%3Ccircle cx='360' cy='220' r='3'/%3E%3Ccircle cx='510' cy='280' r='3'/%3E%3Ccircle cx='220' cy='145' r='2.5'/%3E%3Ccircle cx='300' cy='170' r='2.5'/%3E%3C/g%3E%3C/svg%3E");
  background-size: 240px 240px, 320px 320px, 280px 280px, 360px 360px, 100% 100%, 100% 100%, 520px 360px;
  background-position: 0 0, 0 0, 0 0, 0 0, center, center, 0 0;
  filter: blur(1.2px); animation: tpNeuralDrift 42s linear infinite, tpLiquidFloat 34s ease-in-out infinite alternate;
}}
/* Flowing aurora ribbons and travelling neural signal glows. */
[data-testid="stAppViewContainer"] {{
  background-image:
    radial-gradient(ellipse 70% 24% at 12% 78%, rgba(42,151,255,.15), transparent 72%),
    radial-gradient(ellipse 60% 22% at 88% 26%, rgba(190,92,255,.13), transparent 72%);
  background-size: 180% 180%;
  animation: tpAuroraFlow 38s ease-in-out infinite alternate;
}}
[data-testid="stAppViewContainer"] > .main {{ position: relative; z-index: 1; }}
@keyframes tpNeuralDrift {{
  0% {{ background-position: 0 0, 0 0, 0 0, 0 0, center, center, 0 0; }}
  100% {{ background-position: 0 0, 0 0, 0 0, 0 0, center, center, 520px 360px; }}
}}
@keyframes tpAuroraFlow {{
  0% {{ background-position: 0% 40%; }} 50% {{ background-position: 100% 60%; }} 100% {{ background-position: 20% 80%; }}
}}
@keyframes tpLiquidDrift {{
  0% {{ background-position: 0% 15%; }} 50% {{ background-position: 100% 65%; }} 100% {{ background-position: 35% 100%; }}
}}
@keyframes tpLiquidFloat {{
  0% {{ transform: translate3d(-2%,1%,0) scale(1); }} 100% {{ transform: translate3d(3%,-2%,0) scale(1.08); }}
}}
@media (prefers-reduced-motion: reduce) {{
  [data-testid="stAppViewContainer"]::before, [data-testid="stAppViewContainer"]::after, [data-testid="stAppViewContainer"] {{ animation: none !important; }}
}}

/* Typography and page rhythm */
.block-container {{ max-width: 1440px !important; padding: 2.2rem 2.3rem 5rem !important; }}
[data-testid="stApp"] {{ color: {_tp_ink} !important; }}
h1,h2,h3,h4,h5,h6,p,li,label,[data-testid="stCaptionContainer"] {{ color: {_tp_ink}; }}
[data-testid="stCaptionContainer"], .stMarkdown small {{ color: {_tp_muted_ink} !important; }}

/* Glass surfaces: cards, bordered containers, expanders and chat surfaces */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stChatMessage"],
[data-testid="stForm"],
[data-testid="stMetric"],
[data-testid="stAlert"] {{
  background: {_tp_glass} !important;
  border: 1px solid {_tp_glass_border} !important;
  border-radius: 25px !important;
  box-shadow: 0 18px 48px {_tp_shadow}, inset 0 1px 0 rgba(255,255,255,.18) !important;
  backdrop-filter: blur(24px) saturate(155%) !important;
  -webkit-backdrop-filter: blur(24px) saturate(155%) !important;
}}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {{
  background: transparent !important; border-radius: 22px !important; color: {_tp_ink} !important;
}}
[data-testid="stExpander"] summary:hover {{ background: rgba(255,255,255,.08) !important; }}

/* All controls use translucent pill-like surfaces */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input {{
  background: {_tp_field} !important; color: {_tp_ink} !important;
  border: 1px solid {_tp_glass_border} !important; border-radius: 16px !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.10) !important;
  min-height: 46px !important;
  backdrop-filter: blur(16px) saturate(140%) !important;
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover,
[data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {{
  background: {_tp_field_hover} !important; border-color: rgba(128,174,255,.75) !important;
}}
[data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] *,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {{ color: {_tp_ink} !important; -webkit-text-fill-color: {_tp_ink} !important; }}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"],
[data-baseweb="popover"] [role="option"] {{ background: {_tp_menu} !important; color: {_tp_ink} !important; }}
[data-baseweb="popover"] [role="option"]:hover {{ background: rgba(95,145,240,.22) !important; }}
[data-baseweb="tag"] {{ border-radius: 999px !important; background: rgba(93,135,220,.30) !important; border: 1px solid rgba(160,190,255,.35) !important; }}

/* Buttons: soft glass, curved, responsive */
.stButton > button, [data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {{
  border-radius: 17px !important; min-height: 46px !important;
  border: 1px solid {_tp_glass_border} !important;
  background: linear-gradient(135deg, rgba(255,255,255,.22), rgba(255,255,255,.07)) !important;
  color: {_tp_ink} !important; font-weight: 650 !important;
  box-shadow: 0 10px 28px {_tp_shadow}, inset 0 1px 0 rgba(255,255,255,.22) !important;
  backdrop-filter: blur(18px) saturate(150%) !important;
  transition: transform .22s ease, box-shadow .22s ease, background .22s ease !important;
}}
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover,
[data-testid="stFormSubmitButton"] button:hover {{
  transform: translateY(-2px) !important; box-shadow: 0 16px 34px {_tp_shadow}, inset 0 1px 0 rgba(255,255,255,.28) !important;
  border-color: rgba(140,180,255,.72) !important;
}}
.stButton > button:active {{ transform: scale(.985) !important; }}

/* Tabs, radio controls, sliders and data surfaces */
[data-testid="stTabs"] [role="tab"] {{ border-radius: 14px 14px 0 0 !important; color: {_tp_ink} !important; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{ background: {_tp_glass_strong} !important; box-shadow: inset 0 -2px 0 #6CA8FF !important; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 18px !important; overflow: hidden !important; border: 1px solid {_tp_glass_border} !important; }}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label, [data-testid="stToggle"] label {{ color: {_tp_ink} !important; }}
hr {{ border-color: {_tp_glass_border} !important; }}

/* Keep custom HTML sections and existing brand accents legible */
[data-testid="stAppViewContainer"] .stMarkdown a {{ color: {'#9FC5FF' if _tp_dark_glass else '#155BC0'} !important; }}
[data-testid="stAppViewContainer"] .stMarkdown code {{ border-radius: 8px !important; }}
</style>
""", unsafe_allow_html=True)
