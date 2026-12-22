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

# 참고 이미지 1의 블루·인디고와 화이트 카드 스타일.
PRIMARY = "#5B68C3"
TEAL = "#50BCC8"
TEXT = "#242D45"
MUTED = "#68748B"
BORDER = "#E5E8F2"
GRID = "#EDF0F6"
BG = "#F4F6FB"
FONT = "Pretendard, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, Arial, sans-serif"
TYPE_LABELS = {"long": "롱폼", "shorts": "숏폼"}
COLORS = {"롱폼": PRIMARY, "숏폼": TEAL}
LABELS = {
    COL_COMMENTS: "댓글 참여율",
    COL_LIKES: "좋아요 참여율",
    COL_DURATION: "영상 길이(초)",
    COL_VIEWS: "조회수",
    "type_label": "영상 포맷",
    "date_only": "업로드 날짜",
    COL_TITLE: "영상 제목",
}

# Streamlit의 기본 UI에 색상, 공간, 타이포그래피를 적용.
st.markdown("""
<style>
:root { color-scheme: light; }
.stApp {
    background: #F4F6FB;
    color: #242D45;
    font-family: Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", Arial, sans-serif;
}
[data-testid="stHeader"] { background: #F4F6FB; height: 2.4rem; }
[data-testid="stMainBlockContainer"], .main .block-container {
    max-width: 1500px; padding: 3rem 2.6rem 2.5rem;
}
[data-testid="stVerticalBlock"] { gap: .75rem; }
[data-testid="stHorizontalBlock"] { gap: 1rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-radius: 14px; border-color: #E5E8F2;
    box-shadow: 0 2px 7px rgba(40,53,93,.035);
}
[data-testid="stVerticalBlockBorderWrapper"] > div { border-color: #E5E8F2; }
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] p {
    color: #242D45;
    letter-spacing: -.025em;
}
[data-testid="stCaptionContainer"] p { color: #68748B !important; font-size: .83rem; }
[data-testid="stWidgetLabel"] p { font-size: .81rem; font-weight: 700; color: #536078; }
[data-baseweb="select"] > div, [data-baseweb="input"] {
    background: #fff !important; border: 1px solid #E0E5F0;
    border-radius: 8px;
}
[data-baseweb="select"] * , [data-baseweb="input"] input { color: #242D45 !important; }
[data-baseweb="tab-list"] {
    gap: .6rem; border-bottom: 1px solid #E0E5EF;
}
[data-baseweb="tab"] {
    padding: .55rem .95rem; color: #68748B; font-weight: 650; font-size: .9rem;
}
[data-baseweb="tab"][aria-selected="true"] { color: #5B68C3; }
[data-baseweb="tab-highlight"] { background: #5B68C3 !important; height: 3px; border-radius: 3px; }
[data-testid="stButton"] button, [data-testid="stLinkButton"] a,
[data-testid="stDownloadButton"] button {
    border-radius: 8px; font-weight: 650; border-color: #DDE1ED;
}
[data-testid="stButton"] button:hover, [data-testid="stLinkButton"] a:hover {
    color: #5B68C3; border-color: #5B68C3;
}
[data-testid="stButton"] button[kind="primary"] {
    background: #5B68C3; border-color: #5B68C3; color: white;
}
[data-testid="stButton"] button[kind="primary"]:hover { background: #4855AE; color: white; }
[data-testid="stDataFrame"] { border-radius: 9px; overflow: hidden; }
.project-head {
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    border-top: 5px solid #5B68C3; border-radius: 14px; 
    padding: 1.35rem 1.65rem; background: white; border-left: 1px solid #E5E8F2;
    border-right: 1px solid #E5E8F2; border-bottom: 1px solid #E5E8F2;
}
.project-copy { min-width: 0; }
.project-kicker { color: #5B68C3; font-size: .76rem; font-weight: 750; letter-spacing: .06em; }
.project-head h1 {
    font-size: clamp(1.65rem, 2.1vw, 2.3rem); margin: .35rem 0 .32rem; 
    padding: 0; font-weight: 800; line-height: 1.25; word-break: keep-all;
}
.project-head p { color: #627087; font-size: .92rem; margin: 0; line-height: 1.55; }
.project-meta { padding-left: 1.4rem; border-left: 1px solid #E7EAF2; text-align: right; white-space: nowrap; }
.project-meta b { font-size: .95rem; color: #242D45; }
.project-meta span { font-size: .77rem; color: #68748B; }
.section-title {
    display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:.3rem;
    margin: .55rem 0 .1rem;
}
.section-title strong { font-size: 1.13rem; line-height: 1.4; letter-spacing: -.025em; color: #242D45; }
.section-title span { color:#68748B; font-size:.79rem; }
.card-title { font-weight: 750; font-size: 1.01rem; color: #242D45; letter-spacing: -.02em; margin: 0; }
.card-desc { font-size: .79rem; color: #68748B; margin-top: .19rem; line-height: 1.5; }
.kpi-grid { display:grid; grid-template-columns:repeat(var(--n), minmax(0,1fr)); gap:1rem; }
.kpi {
    border: 1px solid #E5E8F2; background:#fff; border-radius: 13px; padding: 1rem 1.1rem;
    box-shadow: 0 2px 7px rgba(40,53,93,.035); min-width:0;
}
.kpi-label { display:flex; align-items:center; gap:.45rem; color:#68748B; font-size:.81rem; font-weight:650; }
.kpi-symbol {
    width:1.65rem; height:1.65rem; display:inline-flex; justify-content:center; align-items:center;
    border-radius:7px; font-size:.89rem; font-weight:750; color:#5B68C3; background:#EEF0FB;
}
.kpi-value { font-size:clamp(1.2rem, 1.8vw, 1.9rem); font-weight:800; letter-spacing:-.045em; margin:.48rem 0 .18rem; color:#242D45; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
.kpi-sub { color:#68748B; font-size:.75rem; line-height:1.45; }
.insight {
    border-left: 3px solid #5B68C3; border-radius: 7px; background: #F0F2FC;
    padding: .65rem .8rem; color:#414D85; font-size: .82rem; line-height: 1.65;
}
.insight b { color:#4651A0; }
.donut-legend { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.5rem .8rem; }
.donut-item { border-top: 1px solid #EDF0F6; padding-top:.6rem; font-size:.8rem; color:#68748B; }
.donut-item b { display:block; font-size:1rem; color:#242D45; margin-top:.18rem; font-variant-numeric:tabular-nums; }
.dot { display:inline-block; width:.55rem; height:.55rem; border-radius:50%; margin-right:.35rem; }
.footnote { color:#68748B; font-size:.76rem; line-height:1.6; }
@media(max-width: 1050px) {
    [data-testid="stMainBlockContainer"], .main .block-container { padding: 2.5rem 1.2rem; }
    .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
@media(max-width: 620px) {
    [data-testid="stMainBlockContainer"], .main .block-container { padding: 2.3rem .8rem; }
    .project-head { align-items:flex-start; flex-direction:column; padding:1rem; }
    .project-meta { border-left:0; padding-left:0; text-align:left; }
    .kpi-grid { gap:.5rem; }
    .kpi { padding:.8rem; }
    .kpi-value { font-size:1.3rem; }
    .kpi-label { font-size:.74rem; gap:.3rem; }
}
</style>
""", unsafe_allow_html=True)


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
with st.container(border=True):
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
def polish(fig, height=300, legend=True):
    fig.update_layout(
        template="plotly_white", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT),
        margin=dict(l=12, r=20, t=22, b=10),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.12, title_text="", font=dict(size=12),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_size=13, font_family=FONT),
        title=None,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER, tickfont=dict(color=MUTED),
                     automargin=True, title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED),
                     automargin=True, title_font=dict(color=MUTED, size=12))
    return fig


def chart(fig, key):
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key,
                    config={"displaylogo": False, "displayModeBar": "hover", "scrollZoom": False})


# 핵심 비교: 같은 지표 안에서만 막대 길이를 비교하도록 분리
def comparison_chart():
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.16,
                        subplot_titles=("평균 댓글 참여율", "평균 좋아요 참여율"))
    for col_idx, metric in enumerate([COL_COMMENTS, COL_LIKES], start=1):
        values = means[metric].tolist()
        fig.add_trace(go.Bar(
            x=values, y=visible_types, orientation="h",
            marker=dict(color=[COLORS[t] for t in visible_types]),
            text=[fmt_rate(v) for v in values],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y} · %{x:" + RATE_HOVER + "}<extra></extra>",
            width=0.52, showlegend=False
        ), row=1, col=col_idx)
        # 양수/음수 데이터 모두 나타낼 수 있게 축 여백 확보.
        minimum, maximum = min(values + [0]), max(values + [0])
        span = maximum - minimum or .001
        fig.update_xaxes(tickformat=RATE_TICK, showgrid=True,
                         range=[minimum - (span * .28 if minimum < 0 else 0), maximum + span * .38],
                         row=1, col=col_idx)
        fig.update_yaxes(showgrid=False, autorange="reversed", row=1, col=col_idx)
    polish(fig, height=max(195, 100 + 32 * len(visible_types)), legend=False)
    fig.update_layout(margin=dict(l=8, r=25, t=40, b=8))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    fig.update_annotations(font=dict(size=13, color=MUTED, family=FONT))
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


left, right = st.columns([1.8, 1])
with left:
    with st.container(border=True):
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
    with st.container(border=True):
        card_title("영상 포맷 구성", "필터에 포함된 영상 수 기준")
        fig = go.Figure(go.Pie(
            labels=visible_types, values=[int(counts[t]) for t in visible_types],
            hole=.75, sort=False, direction="clockwise",
            marker=dict(colors=[COLORS[t] for t in visible_types], line=dict(color="white", width=3)),
            textinfo="none", hovertemplate="%{label}: %{value:,}개 (%{percent})<extra></extra>"
        ))
        polish(fig, height=180, legend=False)
        fig.update_layout(margin=dict(l=0, r=0, t=6, b=5),
                          annotations=[dict(text=f"<b>{len(filtered_df):,}</b><br><span style='font-size:12px;color:{MUTED}'>전체 영상</span>",
                                            x=.5, y=.5, showarrow=False, font=dict(size=26,color=TEXT))])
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
                with st.container(border=True):
                    card_title(title, "업로드 날짜별 · 영상 포맷별 평균")
                    fig = px.line(daily, x="date_only", y=metric, markers=True, **common,
                                  hover_data={metric: ":" + RATE_HOVER, "영상 수": True})
                    fig.update_traces(line=dict(width=2.7), marker=dict(size=6))
                    polish(fig, 310)
                    fig.update_yaxes(tickformat=RATE_TICK, title=None)
                    fig.update_xaxes(title=None)
                    chart(fig, key)
        st.caption(f"날짜가 있는 영상 {len(time_df):,}개 기준. 업로드일로 집계한 참여율이며 실시간 변화량은 아닙니다.")

with tab_length:
    ca, cb = st.columns(2)
    with ca:
        with st.container(border=True):
            card_title("댓글 참여율 분포", "참여율 구간별 영상 수")
            fig = px.histogram(filtered_df, x=COL_COMMENTS, nbins=30, opacity=.72, **common)
            polish(fig, 340)
            fig.update_layout(barmode="overlay", bargap=.03)
            fig.update_xaxes(tickformat=RATE_TICK)
            fig.update_yaxes(title="영상 수")
            chart(fig, "hist")
            st.caption("분포가 낮은 구간에 몰릴수록 다수의 영상은 참여율이 낮고 일부만 높을 가능성이 있습니다.")
    with cb:
        with st.container(border=True):
            card_title("영상 길이와 댓글 참여율", "영상별 길이와 댓글 참여율의 관계")
            hover = {COL_COMMENTS: ":" + RATE_HOVER, COL_LIKES: ":" + RATE_HOVER}
            if COL_VIEWS in filtered_df:
                hover[COL_VIEWS] = ":,.0f"
            fig = px.scatter(filtered_df, x=COL_DURATION, y=COL_COMMENTS, **common, hover_data=hover)
            fig.update_traces(marker=dict(size=7, opacity=.68, line=dict(width=.4, color="white")))
            polish(fig, 340)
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
            with st.container(border=True):
                card_title(title, "중앙값 · 사분위 범위 · 개별 영상")
                fig = px.box(filtered_df, x="type_label", y=metric, points="all", **common)
                polish(fig, 355, legend=False)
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
    with st.container(border=True):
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
                st.write(selected["_title"])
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
    with st.container(border=True):
        card_title("기초 통계", "필터 적용 데이터의 요약 통계 · 원본 단위")
        metrics = [COL_DURATION, COL_COMMENTS, COL_LIKES]
        st.dataframe(filtered_df[metrics].describe().round(6).rename(columns=LABELS),
                     use_container_width=True)
        grp = filtered_df.groupby("type_label")[metrics].agg(["mean", "median", "std", "count"]).round(6)
        grp.columns = [f"{LABELS[c]} · {dict(mean='평균',median='중앙값',std='표준편차',count='개수')[s]}" for c,s in grp.columns]
        st.dataframe(grp, use_container_width=True)
    with st.container(border=True):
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
