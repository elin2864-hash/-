# -*- coding: utf-8 -*-
"""환승연애4 유튜브 클립 참여 분석 | Streamlit 대시보드
실행: python -m pip install "streamlit>=1.40" pandas openpyxl plotly numpy
      python -m streamlit run app.py
기존 엑셀 파일을 app.py와 동일한 폴더에 두거나, 화면에서 업로드하세요.
"""
from pathlib import Path
from html import escape
from io import BytesIO
from urllib.parse import urlparse
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# 1. 프로젝트 설정
st.set_page_config(page_title="환승연애4 | 클립 참여 분석", page_icon="📊", layout="wide")

COL_TYPE = "type"
COL_DURATION = "duration_final"
COL_DATE = "date_final"
COL_COMMENTS = "Comments_Engagement"
COL_LIKES = "Likes_Engagement"
COL_VIEWS = "viewCount"
COL_URL = "url"
COL_TITLE = "title"
REQUIRED_COLS = [COL_TYPE, COL_DURATION, COL_DATE, COL_COMMENTS, COL_LIKES, COL_URL]
DATA_PATH = Path(__file__).resolve().parent / "2237001_강선우_최종 데이터셋.xlsx"

# 2번 레퍼런스에서 추출한 블루 팔레트: #3C7CEB / #9FC1FC.
# 기본 색상은 .streamlit/config.toml의 [theme]에서 읽으며, 파일이 없으면 아래 기본값 사용.
def theme_color(option, fallback):
    value = st.get_option("theme." + option)
    return value if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) else fallback


def mix_colors(a, b, ratio):
    """ratio=0이면 a, ratio=1이면 b (디자인용 색상 혼합)."""
    ac = tuple(int(a[i:i+2], 16) for i in (1, 3, 5))
    bc = tuple(int(b[i:i+2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x*(1-ratio)+y*ratio):02X}" for x, y in zip(ac, bc))


PRIMARY = theme_color("primaryColor", "#3C7CEB")
SOFT_BLUE = "#9FC1FC" if PRIMARY.upper() == "#3C7CEB" else mix_colors(PRIMARY, "#FFFFFF", .47)
TEXT = theme_color("textColor", "#242A33")
BG = theme_color("backgroundColor", "#F7F7F7")
SURFACE = theme_color("secondaryBackgroundColor", "#FFFFFF")
MUTED = mix_colors(TEXT, "#FFFFFF", .29)
BORDER = "#E2E7EE"
GRID = "#E9EDF3"
TINT = mix_colors(SOFT_BLUE, SURFACE, .78)
PRIMARY_INK = mix_colors(PRIMARY, "#172A45", .33)
FONT = "Pretendard, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, Arial, sans-serif"
TYPE_LABELS = {"long": "롱폼", "shorts": "숏폼"}
COLORS = {"롱폼": PRIMARY, "숏폼": SOFT_BLUE}
LABELS = {
    COL_COMMENTS: "댓글 참여율",
    COL_LIKES: "좋아요 참여율",
    COL_DURATION: "영상 길이(초)",
    COL_VIEWS: "조회수",
    "type_label": "영상 포맷",
    "date_only": "업로드 날짜",
    COL_TITLE: "영상 제목",
}

# Streamlit 레이아웃/타이포그래피/색상 디자인 (분석 로직과 분리)
DASHBOARD_CSS = """
<style>
/* 디자인 토큰: 기본 테마 색상과 그래프 색상은 위의 Python 설정에서 공유합니다. */
:root {
    color-scheme: light;
    --dash-primary: __PRIMARY__;
    --dash-soft-blue: __SOFT_BLUE__;
    --dash-ink: __TEXT__;
    --dash-muted: __MUTED__;
    --dash-bg: __BG__;
    --dash-surface: __SURFACE__;
    --dash-border: __BORDER__;
    --dash-grid: __GRID__;
    --dash-tint: __TINT__;
    --dash-primary-ink: __PRIMARY_INK__;
    --dash-space: 1.5rem;
    --dash-card-pad: 1.65rem;
    --dash-radius: 18px;
}
.stApp {
    background: var(--dash-bg);
    color: var(--dash-ink);
    font-family: Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", Arial, sans-serif;
}
[data-testid="stHeader"] {
    background: var(--dash-bg);
    height: 2.4rem;
}
[data-testid="stMainBlockContainer"], .main .block-container {
    max-width: 1600px;
    padding: 2.65rem clamp(1.55rem, 3.2vw, 3.8rem) 4rem;
}
[data-testid="stVerticalBlock"] { gap: 1rem !important; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
.main .block-container > [data-testid="stVerticalBlock"] { gap: var(--dash-space) !important; }
[data-testid="stHorizontalBlock"] { gap: var(--dash-space) !important; }
[data-testid="stColumn"] { min-width: 0; }
/* Markdown HTML 래퍼의 기본 -1rem 하단 마진 때문에 실제 카드 사이
   간격이 줄어들지 않도록 커스텀 UI 요소에 한해 제거합니다. */
[data-testid="stMarkdownContainer"]:has(> .project-head, > .section-title, > .kpi-grid,
    > .card-title, > .insight, > .donut-legend, > .footnote) { margin-bottom: 0 !important; }
/* 4개 필터가 넓은 화면에서도 한 줄로 유지되도록 정확한 비율의 grid 적용. */
.st-key-surface_filter [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1.05fr) minmax(0, 2fr) minmax(0, 1.25fr);
    align-items: start;
}
.st-key-surface_filter [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    width: 100% !important; max-width: 100% !important; min-width: 0;
}
/* 비교 카드와 구성비 카드의 하단을 같은 선에 맞춤. */
[data-testid="stHorizontalBlock"]:has(.st-key-surface_comparison):has(.st-key-surface_composition) {
    display: grid !important;
    grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
    align-items: stretch;
}
[data-testid="stHorizontalBlock"]:has(.st-key-surface_comparison) > [data-testid="stColumn"] {
    width: 100% !important; max-width: 100% !important;
}
[data-testid="stHorizontalBlock"]:has(.st-key-surface_comparison) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
    height: 100%;
}
[data-testid="stHorizontalBlock"]:has(.st-key-surface_comparison) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {
    flex: 1 1 auto;
}


/* 명도 대비와 가독성을 고려한 기본 텍스트 스케일 */
h1, h2, h3, h4, [data-testid="stMarkdownContainer"] p {
    color: var(--dash-ink);
    font-family: Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", Arial, sans-serif;
    letter-spacing: -.025em;
}
[data-testid="stMarkdownContainer"] p {
    font-size: .98rem;
    line-height: 1.75;
    overflow-wrap: anywhere;
}
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] {
    color: var(--dash-muted) !important;
    font-size: .85rem;
    line-height: 1.7;
    opacity: 1 !important;
}
[data-testid="stWidgetLabel"] p {
    color: var(--dash-ink);
    font-size: .9rem;
    line-height: 1.5;
    font-weight: 650;
    margin-bottom: .25rem;
}

/* 네이티브 Streamlit 입력·버튼·탭 */
[data-baseweb="select"] > div,
[data-baseweb="input"] {
    min-height: 2.95rem;
    background: var(--dash-surface) !important;
    border: 1px solid var(--dash-border);
    border-radius: 10px;
}
[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"]:focus-within {
    border-color: var(--dash-primary);
    box-shadow: 0 0 0 3px var(--dash-tint);
}
[data-baseweb="select"] * ,
[data-baseweb="input"] input {
    font-family: Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", Arial, sans-serif;
    font-size: .94rem;
}
[data-baseweb="select"]:not([aria-disabled="true"]) [role="combobox"],
[data-baseweb="input"] input { color: var(--dash-ink); }
[data-baseweb="tab-list"], [role="tablist"] {
    gap: .25rem;
    border-bottom: 1px solid var(--dash-border);
    min-height: 3.2rem;
}
[data-baseweb="tab"], [data-testid="stTab"] {
    padding: .85rem 1.05rem;
    color: var(--dash-muted);
    font-weight: 600;
    font-size: .95rem;
    white-space: nowrap;
}
[data-baseweb="tab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] {
    color: var(--dash-primary-ink);
    font-weight: 750;
}
[data-baseweb="tab-highlight"] {
    background: var(--dash-primary) !important;
    height: 3px;
    border-radius: 3px;
}
[data-baseweb="tab-panel"] { padding-top: 1.05rem; }
[data-testid="stButton"] button, [data-testid="stLinkButton"] a,
[data-testid="stDownloadButton"] button {
    min-height: 2.9rem;
    border-radius: 10px;
    font-size: .93rem;
    font-weight: 650;
    border-color: var(--dash-border);
}
[data-testid="stButton"] button:hover, [data-testid="stLinkButton"] a:hover,
[data-testid="stDownloadButton"] button:hover {
    color: var(--dash-primary-ink);
    border-color: var(--dash-primary);
    background: var(--dash-tint);
}
[data-testid="stDataFrame"] {
    border-radius: 11px;
    overflow: hidden;
    border: 1px solid var(--dash-border);
}

/* 통일된 카드: key를 지정한 컨테이너에서 실제 카드 배경·패딩을 적용.
   Streamlit의 기본 border 패딩과 중복되지 않도록 border=False 사용. */
[class*="st-key-surface_"] {
    background: var(--dash-surface);
    border: 1px solid var(--dash-border) !important;
    border-radius: var(--dash-radius);
    padding: var(--dash-card-pad) !important;
    box-shadow: 0 3px 14px rgba(27, 42, 64, .035);
    box-sizing: border-box;
    min-width: 0;
}
.st-key-surface_filter { padding: 1.45rem var(--dash-card-pad) !important; }
.st-key-surface_comparison,
.st-key-surface_composition { min-height: 530px; height: 100%; }

/* 프로젝트 제목: 연한 블루 그라데이션은 헤더에만 제한적으로 사용 */
.project-head {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    padding: clamp(1.6rem, 2.55vw, 2.3rem);
    background: linear-gradient(112deg, var(--dash-surface) 50%, var(--dash-tint) 100%);
    border: 1px solid var(--dash-border);
    border-radius: 22px;
    box-shadow: 0 4px 17px rgba(27, 42, 64, .035);
}
.project-copy { min-width: 0; }
.project-kicker {
    color: var(--dash-primary-ink);
    font-size: .84rem;
    font-weight: 750;
    letter-spacing: .015em;
    line-height: 1.5;
}
.project-head h1 {
    font-size: clamp(1.85rem, 2.85vw, 2.7rem);
    margin: .65rem 0 .65rem;
    padding: 0;
    font-weight: 800;
    line-height: 1.23;
    letter-spacing: -.045em;
    word-break: keep-all;
}
.project-head p {
    font-size: 1.04rem;
    color: var(--dash-muted);
    margin: 0;
    line-height: 1.7;
    word-break: keep-all;
}
.project-meta {
    flex: 0 0 auto;
    padding-left: 1.8rem;
    border-left: 1px solid var(--dash-border);
    text-align: left;
    line-height: 1.8;
    white-space: nowrap;
}
.project-meta b { font-size: 1.05rem; color: var(--dash-ink); font-weight: 700; }
.project-meta span { font-size: .85rem; color: var(--dash-muted); }

/* 섹션·카드 제목·설명은 서로 다른 크기로 계층화 */
.section-title {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: .65rem 1.25rem;
    padding-top: .65rem;
}
.section-title strong {
    font-size: 1.56rem;
    line-height: 1.4;
    letter-spacing: -.045em;
    font-weight: 780;
    color: var(--dash-ink);
}
.section-title span { color: var(--dash-muted); font-size: .875rem; line-height: 1.65; }
.card-title {
    font-weight: 750;
    font-size: 1.24rem;
    color: var(--dash-ink);
    letter-spacing: -.035em;
    line-height: 1.4;
    margin: 0;
    word-break: keep-all;
}
.card-desc {
    font-size: .9rem;
    color: var(--dash-muted);
    margin-top: .43rem;
    line-height: 1.7;
    word-break: keep-all;
}

/* KPI는 숫자가 가장 먼저 읽히도록, 카드 내부·외부 여백 분리 */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(var(--n), minmax(0, 1fr));
    gap: var(--dash-space);
    padding-bottom: .35rem;
}
.kpi {
    display: flex;
    flex-direction: column;
    padding: 1.35rem 1.3rem 1.45rem;
    border: 1px solid var(--dash-border);
    background: var(--dash-surface);
    border-radius: var(--dash-radius);
    box-shadow: 0 3px 14px rgba(27, 42, 64, .035);
    min-width: 0;
}
.kpi-label {
    min-height: 2.1rem;
    display: flex;
    align-items: center;
    gap: .55rem;
    color: var(--dash-ink);
    font-size: .93rem;
    font-weight: 680;
    line-height: 1.45;
    word-break: keep-all;
}
.kpi-symbol {
    flex: 0 0 1.95rem;
    width: 1.95rem;
    height: 1.95rem;
    display: inline-flex;
    justify-content: center;
    align-items: center;
    border-radius: 9px;
    font-size: 1.05rem;
    font-weight: 750;
    color: var(--dash-primary-ink);
    background: var(--dash-tint);
}
.kpi-value {
    font-size: clamp(1.5rem, 2.15vw, 2.15rem);
    font-weight: 790;
    letter-spacing: -.04em;
    margin: 1rem 0 .6rem;
    color: var(--dash-ink);
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum";
    line-height: 1.16;
    overflow-wrap: anywhere;
}
.kpi-sub {
    color: var(--dash-muted);
    font-size: .82rem;
    line-height: 1.65;
    margin-top: auto;
    word-break: keep-all;
}
.insight {
    background: var(--dash-tint);
    border-left: 3px solid var(--dash-primary);
    border-radius: 9px;
    padding: .9rem 1rem;
    color: var(--dash-primary-ink);
    font-size: .94rem;
    line-height: 1.8;
    overflow-wrap: anywhere;
}
.insight b { color: var(--dash-primary-ink); font-weight: 780; }
.donut-legend {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .9rem 1.1rem;
}
.donut-item {
    border-top: 1px solid var(--dash-grid);
    padding-top: .85rem;
    font-size: .9rem;
    color: var(--dash-muted);
}
.donut-item b {
    display: block;
    font-size: 1.1rem;
    line-height: 1.5;
    font-weight: 730;
    color: var(--dash-ink);
    margin-top: .35rem;
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}
.dot {
    display: inline-block;
    width: .7rem;
    height: .7rem;
    border-radius: 50%;
    margin-right: .4rem;
    border: 1px solid rgba(35, 48, 75, .08);
    vertical-align: -.025rem;
}
.footnote {
    border-top: 1px solid var(--dash-border);
    margin-top: .8rem;
    padding-top: 1.15rem;
    color: var(--dash-muted);
    font-size: .86rem;
    line-height: 1.7;
}

/* 더 작은 화면에서는 카드 개수를 줄여 제목과 숫자가 눌리지 않도록 처리 */
@media(max-width: 1190px) {
    .kpi-grid { grid-template-columns: repeat(6, minmax(0, 1fr)); }
    .kpi-grid > .kpi { grid-column: span 2; }
    .kpi-grid:has(> .kpi:nth-child(5):last-child) > .kpi:nth-child(n+4),
    .kpi-grid:has(> .kpi:nth-child(4):last-child) > .kpi { grid-column: span 3; }
    .kpi-value { font-size: 1.83rem; }
}
@media(max-width: 1040px) {
    .st-key-surface_filter [data-testid="stHorizontalBlock"] {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media(max-width: 920px) {
    :root { --dash-space: 1.2rem; --dash-card-pad: 1.3rem; }
    .project-head { padding: 1.5rem; gap: 1.2rem; }
    .project-meta { padding-left: 1.2rem; }
    .st-key-surface_comparison, .st-key-surface_composition { min-height: 0; height: auto; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-grid > .kpi,
    .kpi-grid:has(> .kpi:nth-child(5):last-child) > .kpi:nth-child(n+4),
    .kpi-grid:has(> .kpi:nth-child(4):last-child) > .kpi { grid-column: span 1; }
    .kpi-grid:has(> .kpi:nth-child(5):last-child) > .kpi:last-child { grid-column: 1 / -1; }
}
@media(max-width: 760px) {
    [data-testid="stHorizontalBlock"] {
        display: flex !important; flex-direction: column; flex-wrap: nowrap !important;
        align-items: stretch !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important; max-width: 100% !important; flex: 0 0 auto !important;
    }
    [data-testid="stHorizontalBlock"]:has(.st-key-surface_comparison):has(.st-key-surface_composition) {
        grid-template-columns: minmax(0, 1fr);
    }
}
@media(max-width: 680px) {
    .st-key-surface_filter [data-testid="stHorizontalBlock"] { grid-template-columns: minmax(0, 1fr); }
    :root { --dash-space: 1.1rem; --dash-card-pad: 1.05rem; }
    [data-testid="stMainBlockContainer"], .main .block-container {
        padding: 2.65rem 1rem 2rem;
    }
    .project-head { align-items: flex-start; flex-direction: column; padding: 1.3rem; gap: 1.15rem; }
    .project-head h1 { font-size: 1.85rem; }
    .project-head p { font-size: .96rem; }
    .project-meta { border-left: 0; border-top: 1px solid var(--dash-border); padding: .9rem 0 0; width: 100%; text-align: left; }
    .section-title strong { font-size: 1.4rem; }
    .card-title { font-size: 1.15rem; }
    .kpi { padding: 1.05rem .95rem; }
    .kpi-value { font-size: 1.55rem; }
    .kpi-label { font-size: .82rem; gap: .4rem; }
    .kpi-symbol { width: 1.65rem; height: 1.65rem; flex-basis: 1.65rem; font-size: .9rem; }
    .kpi-sub { font-size: .78rem; }
    .donut-legend { gap: .7rem; }
}
@media(max-width: 370px) {
    .kpi-grid { grid-template-columns: 1fr; }
    .kpi-grid > .kpi { grid-column: 1 / -1 !important; }
}
</style>
"""
for token, value in {
    "__PRIMARY__": PRIMARY, "__SOFT_BLUE__": SOFT_BLUE, "__TEXT__": TEXT,
    "__MUTED__": MUTED, "__BG__": BG, "__SURFACE__": SURFACE,
    "__BORDER__": BORDER, "__GRID__": GRID, "__TINT__": TINT,
    "__PRIMARY_INK__": PRIMARY_INK,
}.items():
    DASHBOARD_CSS = DASHBOARD_CSS.replace(token, value)
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)


def surface(key):
    """네이티브 컨테이너 기반의 UI 카드. 스타일만 변경하며 내용은 유지."""
    return st.container(border=False, key="surface_" + key)



def section(name, context=""):
    st.markdown(
        f'<div class="section-title"><strong>{escape(str(name))}</strong>'
        f'<span>{escape(str(context))}</span></div>', unsafe_allow_html=True
    )


def card_title(title, desc=""):
    st.markdown(
        f'<div class="card-title">{escape(title)}</div>'
        f'<div class="card-desc">{escape(desc)}</div>', unsafe_allow_html=True
    )


def html_insight(body):
    # 호출부는 직접 생성한 HTML과 escape 처리된 데이터만 전달.
    st.markdown(f'<div class="insight">{body}</div>', unsafe_allow_html=True)


st.markdown("""
<div class="project-head">
  <div class="project-copy">
    <div class="project-kicker">빅데이터 분석 · 기말 프로젝트</div>
    <h1>환승연애4 유튜브 클립 참여 분석</h1>
    <p>숏폼과 롱폼의 댓글·좋아요 참여율은 어떻게 다를까?</p>
  </div>
  <div class="project-meta">
    <span>분석 대상</span><br><b>YouTube 숏폼 · 롱폼</b><br>
    <span>2237001 강선우</span>
  </div>
</div>
""", unsafe_allow_html=True)

# 2. 데이터 불러오기 (파일이 없을 때도 정상적으로 안내)
@st.cache_data(show_spinner=False)
def load_data(data_bytes):
    return pd.read_excel(BytesIO(data_bytes))


if DATA_PATH.is_file():
    input_bytes = DATA_PATH.read_bytes()
    source_name = DATA_PATH.name
else:
    st.info("기존 엑셀 파일을 app.py와 같은 폴더에 두거나 아래에서 업로드해 주세요.")
    uploaded = st.file_uploader("분석용 엑셀 데이터셋", type=["xlsx"])
    if uploaded is None:
        st.stop()
    input_bytes = uploaded.getvalue()
    source_name = uploaded.name

try:
    raw_df = load_data(input_bytes)
except Exception as exc:
    st.error(f"엑셀을 불러오지 못했습니다: {exc}")
    st.stop()

df = raw_df.copy()
df.columns = df.columns.astype(str).str.strip()
missing = [c for c in REQUIRED_COLS if c not in df.columns]
if missing:
    st.error("필수 컬럼 누락: " + ", ".join(missing))
    st.write("현재 컬럼:", list(df.columns))
    st.stop()

# 3. 기존 데이터 전처리 로직 유지
df[COL_TYPE] = df[COL_TYPE].astype("string").str.strip().str.lower().replace({
    "short": "shorts", "short-form": "shorts", "shortform": "shorts",
    "reels": "shorts", "숏폼": "shorts", "long-form": "long",
    "longform": "long", "video": "long", "롱폼": "long", "": pd.NA,
})
df[COL_URL] = df[COL_URL].astype("string").str.strip().replace("", pd.NA)
for col in [COL_DURATION, COL_COMMENTS, COL_LIKES, COL_VIEWS]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors="coerce")
base_df = df.dropna(subset=[COL_TYPE, COL_DURATION, COL_COMMENTS, COL_LIKES, COL_URL]).copy()
base_df["type_label"] = base_df[COL_TYPE].map(TYPE_LABELS).fillna(base_df[COL_TYPE])
base_df["date_only"] = base_df[COL_DATE].dt.date
if base_df.empty:
    st.warning("유효한 분석 데이터가 없습니다. 필수 컬럼의 결측값을 확인해 주세요.")
    st.stop()

# 알려진 두 포맷을 고정 순서로, 그 외 원본 값은 별도로 표시.
all_labels = list(base_df["type_label"].unique())
type_order = [x for x in ["숏폼", "롱폼"] if x in all_labels] + sorted(
    x for x in all_labels if x not in ["숏폼", "롱폼"]
)
extra_colors = ["#9AA2C9", "#E1AC7F", "#8996A5", "#BBA8D6"]
for idx, label in enumerate(type_order):
    COLORS.setdefault(label, extra_colors[idx % len(extra_colors)])


def date_span(data):
    valid = data[COL_DATE].dropna()
    return "날짜 정보 없음" if valid.empty else (
        f"{valid.min():%Y.%m.%d} – {valid.max():%Y.%m.%d}"
    )


# 4. 상단 공통 필터
with surface("filter"):
    a, b, c, d = st.columns([1.15, 1.05, 2.0, 1.25])
    with a:
        chosen_type = st.selectbox("영상 포맷", ["전체"] + type_order)
    with b:
        valid_dates = base_df[COL_DATE].dropna()
        period_filter = st.selectbox("분석 기간", ["전체 기간", "기간 지정"],
                                     disabled=valid_dates.empty)
    with c:
        if valid_dates.empty:
            st.markdown("**업로드 날짜**")
            st.caption("날짜 데이터 없음")
            selected_dates = None
        else:
            low, high = valid_dates.min().date(), valid_dates.max().date()
            selected_dates = st.date_input(
                "업로드 날짜 범위", value=(low, high), min_value=low, max_value=high,
                disabled=period_filter != "기간 지정", format="YYYY.MM.DD"
            )
    with d:
        rate_display = st.selectbox(
            "참여율 표시 단위", ["원본 수치", "백분율(×100)"],
            help="엑셀 참여율이 0~1의 비율로 저장된 경우에만 백분율을 선택하세요."
        )

filtered_df = base_df.copy()
if chosen_type != "전체":
    filtered_df = filtered_df[filtered_df["type_label"] == chosen_type].copy()
if period_filter == "기간 지정" and selected_dates is not None:
    if len(selected_dates) != 2:
        st.info("시작일과 종료일을 모두 선택해 주세요.")
        st.stop()
    start, end = sorted(selected_dates)
    filtered_df = filtered_df[
        filtered_df["date_only"].notna() &
        (filtered_df["date_only"] >= start) &
        (filtered_df["date_only"] <= end)
    ].copy()
if filtered_df.empty:
    st.warning("선택한 조건의 영상이 없습니다. 상단 필터를 조정해 주세요.")
    st.stop()

use_percent = rate_display == "백분율(×100)"
# 계산은 원본 수치로 유지하고, 표시 형식만 바꿈.
def fmt_rate(value):
    if pd.isna(value):
        return "—"
    return f"{value:.3%}" if use_percent else f"{value:.6f}"


def fmt_value(value, column):
    if pd.isna(value):
        return "—"
    if column in (COL_COMMENTS, COL_LIKES):
        return fmt_rate(value)
    if column == COL_VIEWS:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


RATE_TICK = ".2%" if use_percent else ".4~g"
RATE_HOVER = ".3%" if use_percent else ".6f"
visible_types = [t for t in type_order if t in set(filtered_df["type_label"])]
counts = filtered_df["type_label"].value_counts().reindex(visible_types)
means = filtered_df.groupby("type_label")[[COL_COMMENTS, COL_LIKES]].mean().reindex(visible_types)


# 5. 핵심 KPI
section("분석 개요", f"{date_span(filtered_df)}  ·  유효 데이터 {len(filtered_df):,} / {len(base_df):,}개")
kpis = [
    ("▤", "분석 영상 수", f"{len(filtered_df):,}개",
     " · ".join(f"{t} {int(counts[t]):,}개" for t in visible_types)),
    ("“", "평균 댓글 참여율", fmt_rate(filtered_df[COL_COMMENTS].mean()), "영상별 참여율의 산술평균"),
    ("♥", "평균 좋아요 참여율", fmt_rate(filtered_df[COL_LIKES].mean()), "영상별 참여율의 산술평균"),
    ("◷", "평균 영상 길이", f"{filtered_df[COL_DURATION].mean():,.1f}초", "duration_final 기준"),
]
if COL_VIEWS in filtered_df and filtered_df[COL_VIEWS].notna().any():
    kpis.append(("▷", "평균 조회수", f"{filtered_df[COL_VIEWS].mean():,.0f}회",
                 f"조회수 유효 영상 {filtered_df[COL_VIEWS].count():,}개"))

kpi_html = "".join(
    f'<div class="kpi"><div class="kpi-label"><span class="kpi-symbol">{escape(symbol)}</span>{escape(label)}</div>'
    f'<div class="kpi-value">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div></div>'
    for symbol, label, value, sub in kpis
)
st.markdown(f'<div class="kpi-grid" style="--n:{len(kpis)}">{kpi_html}</div>', unsafe_allow_html=True)


# 6. Plotly 공통 테마
def polish(fig, height=370, legend=True):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=14, color=TEXT),
        margin=dict(l=16, r=22, t=40 if legend else 20, b=25),
        showlegend=legend,
        legend=dict(
            orientation="h",
            x=0,
            y=1.08,
            yanchor="bottom",
            title_text="",
            font=dict(size=13),
            bgcolor="rgba(0,0,0,0)"
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D1D5DB",
            font=dict(
                size=14,
                family=FONT,
                color="#666666"
            )
        ),
        title=None
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(color=MUTED, size=12),
        automargin=True,
        title_font=dict(color=TEXT, size=13)
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=MUTED, size=12),
        automargin=True,
        title_font=dict(color=TEXT, size=13)
    )

    return fig


def chart(fig, key):
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key,
                    config={"displaylogo": False, "displayModeBar": "hover", "scrollZoom": False})


# 핵심 비교: 같은 지표 안에서만 막대 길이를 비교하도록 분리
def comparison_chart():
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.29,
                        subplot_titles=("평균 댓글 참여율", "평균 좋아요 참여율"))
    for row_idx, metric in enumerate([COL_COMMENTS, COL_LIKES], start=1):
        values = means[metric].tolist()
        fig.add_trace(go.Bar(
            x=values, y=visible_types, orientation="h",
            marker=dict(color=[COLORS[t] for t in visible_types],
                        line=dict(color=[mix_colors(COLORS[t], TEXT, .12) for t in visible_types], width=.8)),
            text=[fmt_rate(v) for v in values],
            textfont=dict(size=14, color=TEXT),
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y} · %{x:" + RATE_HOVER + "}<extra></extra>",
            width=0.53, showlegend=False
        ), row=row_idx, col=1)
        # 축 범위는 각 지표별로 독립 적용하여 기존 비교 방식 그대로 유지.
        minimum, maximum = min(values + [0]), max(values + [0])
        span = maximum - minimum or .001
        fig.update_xaxes(tickformat=RATE_TICK, showgrid=True, nticks=4,
                         range=[minimum - (span * .35 if minimum < 0 else 0), maximum + span * .45],
                         row=row_idx, col=1)
        fig.update_yaxes(showgrid=False, autorange="reversed", row=row_idx, col=1)
    polish(fig, height=max(285, 168 + 55 * len(visible_types)), legend=False)
    fig.update_layout(margin=dict(l=10, r=24, t=38, b=22), bargap=.35)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, tickfont=dict(size=12, color=MUTED))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=13, color=TEXT))
    fig.update_annotations(font=dict(size=15, color=TEXT, family=FONT), xanchor="left", x=0)
    return fig


def comparison_sentence(metric, label):
    if not {"숏폼", "롱폼"}.issubset(means.index):
        return None
    short, long = means.loc["숏폼", metric], means.loc["롱폼", metric]
    if np.isclose(short, long, rtol=1e-10, atol=1e-15):
        return f"{label}은 두 포맷 평균이 동일"
    leader = "숏폼" if short > long else "롱폼"
    high, low = max(short, long), min(short, long)
    ratio = f" · {high / low:.2f}배" if low > 0 else ""
    return f"{label}은 <b>{leader}</b> 우세{ratio}"


left, right = st.columns([1.6, 1], gap="medium")
with left:
    with surface("comparison"):
        card_title("숏폼 vs 롱폼 참여율 비교", "포맷별 평균을 비교합니다. 두 지표의 축 범위는 각각 다릅니다.")
        chart(comparison_chart(), "comparison")
        lines = [comparison_sentence(COL_COMMENTS, "댓글 참여율"),
                 comparison_sentence(COL_LIKES, "좋아요 참여율")]
        if all(lines):
            html_insight("  ｜  ".join(lines))
        else:
            html_insight("숏폼과 롱폼의 비교 결과를 확인하려면 포맷 및 기간 필터에서 두 포맷이 모두 포함되도록 선택해 주세요.")
        st.caption("기술통계 기반 비교이며 통계적 유의성이나 인과관계를 의미하지 않습니다.")

with right:
    with surface("composition"):
        card_title("영상 포맷 구성", "필터에 포함된 영상 수 기준")
        fig = go.Figure(go.Pie(
            labels=visible_types, values=[int(counts[t]) for t in visible_types],
            hole=.72, sort=False, direction="clockwise",
            marker=dict(colors=[COLORS[t] for t in visible_types], line=dict(color=SURFACE, width=4)),
            textinfo="none", hovertemplate="%{label}: %{value:,}개 (%{percent})<extra></extra>"
        ))
        polish(fig, height=310, legend=False)
        fig.update_layout(margin=dict(l=0, r=0, t=6, b=5),
                          annotations=[dict(text=f"<b>{len(filtered_df):,}</b><br><span style='font-size:14px;color:{MUTED}'>전체 영상</span>",
                                            x=.5, y=.5, showarrow=False, font=dict(size=38,color=TEXT))])
        chart(fig, "donut")
        items = "".join(
            f'<div class="donut-item"><span class="dot" style="background:{COLORS[t]}"></span>{escape(t)}'
            f'<b>{int(counts[t]):,}개 · {counts[t] / len(filtered_df):.1%}</b></div>'
            for t in visible_types
        )
        st.markdown(f'<div class="donut-legend">{items}</div>', unsafe_allow_html=True)

# 7. 상세 시각화 / 기존 기능
section("상세 분석", "필터 연동 · 그래프에 마우스를 올리면 상세 수치 확인")
tab_time, tab_length, tab_box, tab_rank, tab_data = st.tabs(
    ["시간별 추이", "참여율 분포·영상 길이", "포맷별 분포", "상위 10% 영상", "데이터·기초 통계"]
)
common = dict(color="type_label", color_discrete_map=COLORS,
              category_orders={"type_label": type_order}, labels=LABELS)

with tab_time:
    time_df = filtered_df.dropna(subset=[COL_DATE]).copy()
    if time_df.empty:
        st.info("선택 조건에서 유효한 업로드 날짜가 없습니다.")
    else:
        daily = (time_df.groupby(["date_only", "type_label"], as_index=False)
                 .agg(**{COL_COMMENTS: (COL_COMMENTS, "mean"), COL_LIKES: (COL_LIKES, "mean"),
                         "영상 수": (COL_TYPE, "size")})
                 .sort_values("date_only"))
        ca, cb = st.columns(2)
        for pane, metric, title, key in [
            (ca, COL_COMMENTS, "일자별 평균 댓글 참여율", "daily_comments"),
            (cb, COL_LIKES, "일자별 평균 좋아요 참여율", "daily_likes"),
        ]:
            with pane:
                with surface(key):
                    card_title(title, "업로드 날짜별 · 영상 포맷별 평균")
                    fig = px.line(daily, x="date_only", y=metric, markers=True, **common,
                                  hover_data={metric: ":" + RATE_HOVER, "영상 수": True})
                    for trace in fig.data:
                        color = COLORS.get(trace.name, PRIMARY)
                        trace.update(line=dict(width=3, color=color,
                                               dash="dash" if trace.name == "숏폼" else "solid"),
                                     marker=dict(size=8, color=color, line=dict(width=1.2, color=mix_colors(color, TEXT, .22))))
                    polish(fig, 385)
                    fig.update_yaxes(tickformat=RATE_TICK, title=None)
                    fig.update_xaxes(title=None)
                    chart(fig, key)
        st.caption(f"날짜가 있는 영상 {len(time_df):,}개 기준. 업로드일로 집계한 참여율이며 실시간 변화량은 아닙니다.")

with tab_length:
    ca, cb = st.columns(2)
    with ca:
        with surface("hist"):
            card_title("댓글 참여율 분포", "참여율 구간별 영상 수")
            fig = px.histogram(filtered_df, x=COL_COMMENTS, nbins=30, opacity=.72, **common)
            polish(fig, 385)
            fig.update_layout(barmode="overlay", bargap=.03)
            fig.update_xaxes(tickformat=RATE_TICK)
            fig.update_yaxes(title="영상 수")
            chart(fig, "hist")
            st.caption("분포가 낮은 구간에 몰릴수록 다수의 영상은 참여율이 낮고 일부만 높을 가능성이 있습니다.")
    with cb:
        with surface("scatter"):
            card_title("영상 길이와 댓글 참여율", "영상별 길이와 댓글 참여율의 관계")
            hover = {COL_COMMENTS: ":" + RATE_HOVER, COL_LIKES: ":" + RATE_HOVER}
            if COL_VIEWS in filtered_df:
                hover[COL_VIEWS] = ":,.0f"
            fig = px.scatter(filtered_df, x=COL_DURATION, y=COL_COMMENTS, **common, hover_data=hover)
            fig.update_traces(marker=dict(size=8, opacity=.72, line=dict(width=.65, color=SURFACE)))
            polish(fig, 385)
            fig.update_yaxes(tickformat=RATE_TICK)
            chart(fig, "scatter")
            st.caption("영상 길이에 따른 경향을 관찰합니다. 길이와 참여율의 인과관계는 판단하지 않습니다.")

with tab_box:
    ca, cb = st.columns(2)
    for pane, metric, title, key in [
        (ca, COL_COMMENTS, "포맷별 댓글 참여율 분포", "box_comments"),
        (cb, COL_LIKES, "포맷별 좋아요 참여율 분포", "box_likes"),
    ]:
        with pane:
            with surface(key):
                card_title(title, "중앙값 · 사분위 범위 · 개별 영상")
                fig = px.box(filtered_df, x="type_label", y=metric, points="all", **common)
                polish(fig, 400, legend=False)
                fig.update_yaxes(tickformat=RATE_TICK, title=None)
                fig.update_xaxes(title=None)
                chart(fig, key)
    st.caption("상자와 개별 점을 이용해 포맷별 분산, 중앙값, 이상치를 비교합니다.")

# 8. 상위 10% 영상: 90퍼센타일이라는 기존 계산 기준 유지
def safe_video_url(value):
    try:
        url = str(value).strip()
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            # YouTube Shorts URL도 Streamlit에서 재생 가능한 watch URL로 정규화.
            host = (parsed.hostname or "").lower()
            if host in ("youtube.com", "www.youtube.com", "m.youtube.com") and parsed.path.startswith("/shorts/"):
                clip_id = parsed.path.split("/")[2]
                if clip_id:
                    return f"https://www.youtube.com/watch?v={clip_id}"
            return url
    except ValueError:
        pass
    return None


with tab_rank:
    with surface("rank"):
        card_title("상위 10% 영상", "선택 지표의 90퍼센타일 이상인 영상을 확인하고 재생합니다.")
        options = {"댓글 참여율": COL_COMMENTS, "좋아요 참여율": COL_LIKES}
        if COL_VIEWS in filtered_df:
            options["조회수"] = COL_VIEWS
        metric_label = st.selectbox("정렬 기준", list(options))
        metric_col = options[metric_label]
        series = filtered_df[metric_col].dropna()
        if series.empty:
            st.info("이 지표에 유효한 값이 없습니다.")
        else:
            threshold = series.quantile(.90)
            top_df = filtered_df[filtered_df[metric_col] >= threshold].sort_values(metric_col, ascending=False).copy()
            top_df["_title"] = (
                top_df[COL_TITLE].fillna("제목 없음").astype(str)
                if COL_TITLE in top_df else [f"영상 {i + 1}" for i in range(len(top_df))]
            )
            html_insight(f"<b>기준값 {fmt_value(threshold, metric_col)}</b> · 상위 {len(top_df):,}개 / 유효 {len(series):,}개 영상")
            st.caption("90퍼센타일 이상 기준이므로 동점 영상도 포함될 수 있습니다.")
            playlist = top_df.head(30).reset_index(drop=True)
            list_pane, video_pane = st.columns([1.2, 1])
            with list_pane:
                labels = [
                    f"{i+1:02d}. {row['_title']} · {fmt_value(row[metric_col], metric_col)}"
                    for i, row in playlist.iterrows()
                ]
                # 목록이 달라지면 기본 선택으로 돌아가고, 현재 필터 소속 영상만 재생.
                signature = "|".join(str(x) for x in playlist[COL_URL])
                from hashlib import sha256
                pick_key = "rank_" + sha256((metric_col + signature).encode()).hexdigest()[:16]
                picked = st.selectbox("재생할 영상 선택", range(len(playlist)),
                                      format_func=lambda i: labels[i], key=pick_key)
                display = playlist[["_title", "type_label", "date_only", metric_col]].copy()
                display.insert(0, "순위", range(1, len(display) + 1))
                display[metric_col] = display[metric_col].map(lambda x: fmt_value(x, metric_col))
                st.dataframe(display.rename(columns={"_title": "영상 제목", **LABELS}),
                             use_container_width=True, hide_index=True)
                st.caption(f"최대 30개 표시 · 현재 {len(playlist)}개")
            with video_pane:
                selected = playlist.iloc[picked]
                st.markdown("**선택한 영상**")
                st.markdown(f'<div class="card-title">{escape(str(selected["_title"]))}</div>', unsafe_allow_html=True)
                st.caption(f"{selected['type_label']} · {selected['date_only'] if pd.notna(selected['date_only']) else '날짜 없음'}")
                url = safe_video_url(selected[COL_URL])
                if url:
                    try:
                        st.video(url)
                    except Exception:
                        st.info("앱 내 재생을 지원하지 않는 영상입니다. 원본 링크를 이용해 주세요.")
                    st.link_button("YouTube 원본 영상 열기", str(selected[COL_URL]))
                    st.caption("YouTube에서 임베드가 제한된 영상은 원본 링크로 열어 주세요.")
                else:
                    st.info("유효한 영상 URL이 없습니다.")

# 9. 기초 통계 및 CSV 다운로드
with tab_data:
    with surface("stats"):
        card_title("기초 통계", "필터 적용 데이터의 요약 통계 · 원본 단위")
        metrics = [COL_DURATION, COL_COMMENTS, COL_LIKES]
        st.dataframe(filtered_df[metrics].describe().round(6).rename(columns=LABELS),
                     use_container_width=True)
        grp = filtered_df.groupby("type_label")[metrics].agg(["mean", "median", "std", "count"]).round(6)
        grp.columns = [f"{LABELS[c]} · {dict(mean='평균',median='중앙값',std='표준편차',count='개수')[s]}" for c,s in grp.columns]
        st.dataframe(grp, use_container_width=True)
    with surface("data"):
        card_title("분석 데이터", f"원본 파일: {source_name}")
        preview_cols = [c for c in [COL_DATE,COL_TYPE,COL_DURATION,COL_COMMENTS,COL_LIKES,COL_VIEWS,COL_URL,COL_TITLE]
                        if c in filtered_df]
        preview = filtered_df[preview_cols].reset_index(drop=True)
        st.dataframe(preview, hide_index=True, use_container_width=True)
        st.download_button("필터 적용 데이터 CSV 다운로드",
                           preview.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name="환승연애4_필터_데이터.csv", mime="text/csv")
        st.caption(f"원본 {len(raw_df):,}행 · 필수값 유효 {len(base_df):,}행 · 현재 필터 {len(filtered_df):,}행")

st.markdown('<div class="footnote">분석 기준: 영상별 댓글·좋아요 참여율의 산술평균 · 날짜는 date_final 기준 · 원본 데이터의 참여율 산식을 유지합니다.</div>',
            unsafe_allow_html=True)
