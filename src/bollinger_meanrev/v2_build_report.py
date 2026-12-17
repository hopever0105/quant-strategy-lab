# -*- coding: utf-8 -*-
"""보고서 생성 v2(R-1 비용 고침 반영): python v2_build_report.py [초안|최종] → 보고서_<이름>.docx + pdf"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CH = HERE / "charts"
KIND = sys.argv[1] if len(sys.argv) > 1 else "초안"
OUT = HERE / f"보고서_{KIND}.docx"
NAVY = "1F3864"
JOB = Path(r"C:\Users\arlo0\OneDrive\바탕 화면\송호빈\1_취업")
sys.path.insert(0, str(JOB / "jobapp"))


def rd(f, **k):
    return pd.read_csv(RES / f, **k)


def pc(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{d}f}%"


def f2(x, d=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


S1 = rd("1_요약.csv")
X1 = rd("v2_1_횡단면.csv", index_col=0)
V2 = rd("v2_대조.csv")
CHK = rd("v2_기준값점검.csv", index_col=0)
C1 = rd("1_데이터검사.csv", index_col=0)
Y1 = rd("1_연도별.csv", index_col=0)
G2 = rd("2_격자.csv")
X2 = rd("2_횡단면.csv", index_col=0)
R3 = rd("3_강건성.csv")
T3 = rd("3_건당비교.csv")
X3 = rd("v2_3_횡단면.csv", index_col=0)
F4 = rd("4_같은보유기간_무작위대조.csv")
H4 = rd("4_미국RSI결합_절반.csv")
mkkr = pd.read_pickle(HERE / "work" / "mk_KR.pkl")
mkus = pd.read_pickle(HERE / "work" / "mk_US.pkl")

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
st.font.size = Pt(10)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(1.8)
_first = [True]


def H(text, lv=1):
    p = doc.add_heading(text, level=lv)
    for r in p.runs:
        r.font.name = "Calibri"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
        r.font.color.rgb = RGBColor.from_string(NAVY)
    p.paragraph_format.keep_with_next = True
    if lv == 1:
        if not _first[0]:
            p.paragraph_format.page_break_before = True
        _first[0] = False
    return p


def P(text, bold=False, keep=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = keep
    return p


def B(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(2)


def shade(cell, color):
    tcPr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def T(header, rows, widths=None, size=8):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, NAVY)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
            if i > 0:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if len(rows) <= 20:
        for row in t.rows[:-1]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def IMG(f, w=16.5):
    doc.add_picture(str(f), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def row_of(df, name):
    return df[df["전략"] == name].iloc[0]


def perf_rows(df, names, gross=False):
    out = []
    for n in names:
        r = row_of(df, n)
        x = [n, pc(r["연수익(CAGR)"])]
        if gross:
            x.append(pc(r.get("비용 전 연수익", np.nan)))
        x += [f2(r["샤프"]), pc(r["최대낙폭"]), pc(r.get("알파(연)", np.nan)), f2(r.get("알파 t", np.nan)), str(r.get("이긴 해", "-"))]
        if n.endswith("코스피") or n.endswith("SPY"):
            x[-3:] = ["-", "-", "-"]
        out.append(x)
    return out


# 핵심 숫자
kr_b = row_of(S1, "KR 기본(200일선 위, k=2)")
us_b = row_of(S1, "US 기본(200일선 위, k=2)")
kr_i = row_of(S1, "KR 코스피")
us_i = row_of(S1, "US SPY")
kr_best = row_of(R3, "KR k=2.5, regime=True · 전체")
us_best = row_of(R3, "US H=20 · 전체")
us_rsi = row_of(R3, "US H=20 + 2일 RSI<10, k=2.0")
f4 = F4.set_index(["시장", "보유일"])

# ------------------------------------------------------------ 표지
p = doc.add_paragraph()
r = p.add_run("볼린저밴드 하단 평균회귀 검증 보고서 (한국·미국)" + (" — 초안" if KIND == "초안" else ""))
r.bold = True
r.font.size = Pt(16)
r.font.color.rgb = RGBColor.from_string(NAVY)
P("200일 이동평균선 위에 있는 종목이 볼린저밴드 하단(20일 평균 − 2표준편차) 아래로 마감하면 사서, 20일 평균선으로 돌아오면 파는 규칙. "
  "한국 2000~2026, 미국 2000~2026. 포트폴리오 검증용이며 실제 매매는 하지 않는다.")

# ------------------------------------------------------------ 1. 요약
H("1. 요약")
B(f"기본 규칙(2표준편차 아래 진입, 중심선 회복 또는 10거래일 뒤 청산, 20자리 동일 금액)은 한국에서 연 {pc(kr_b['연수익(CAGR)'])}"
  f"(코스피 {pc(kr_i['연수익(CAGR)'])}), 미국에서 연 {pc(us_b['연수익(CAGR)'])}(SPY {pc(us_i['연수익(CAGR)'])})로 둘 다 지수보다 낮았다.")
B(f"한국은 비용 전에는 거의 0(연 {pc(row_of(G2, 'KR k=2.0')['비용 전 연수익'])})이고, 한 해 약 {row_of(G2, 'KR k=2.0')['연 거래 수']:.0f}건을 사고팔며 낸 "
  "왕복 0.5% 비용이 그대로 손실이 됐다. 문제는 비용보다 신호가 약하다는 점이다.")
B(f"같은 기간을 정확히 보유한 무작위 진입과 비교하면, 한국은 5일 보유에서만 건당 +{(f4.loc[('KR', 5), '차이(건당)']) * 100:.2f}%p 앞서고(t {f4.loc[('KR', 5), '차이 t']:.1f}) "
  f"20일 보유에서는 오히려 {(f4.loc[('KR', 20), '차이(건당)']) * 100:.2f}%p 뒤졌다. 짧은 반등 뒤 다시 밀리는 모양이다.")
B(f"미국은 보유 5·10·20일 모두 무작위보다 건당 +0.1~0.3%p 높았다(t 1.9~2.3). 최대 20일 보유안이 연 {pc(us_best['연수익(CAGR)'])}, "
  f"2일 RSI < 10을 더한 안이 연 {pc(us_rsi['연수익(CAGR)'])}였지만 뒤 절반(2013년 이후) 알파는 마이너스였다.")
B(f"매일 종목 순위(BRAIN 형태)로 보면 신호는 분명히 있다(한국 일평균 롱숏 {X1.loc['KR 횡단면 −z 200일선 위만', '일평균 롱숏(bp)']:.1f}bp, t "
  f"{X1.loc['KR 횡단면 −z 200일선 위만', 't값']:.1f}; 미국 {X1.loc['US 횡단면 −z 200일선 위만', '일평균 롱숏(bp)']:.1f}bp, t {X1.loc['US 횡단면 −z 200일선 위만', 't값']:.1f}). "
  "다만 하루 회전율이 약 38%라 비용을 제대로 빼면(고친 식) 한국 연 −73.3%, 미국 연 −24.8%로 크게 손실이고, 뒤 절반에서는 신호 크기도 절반 이하로 줄었다.")
B("비용 식 정정: 처음 계산은 매일 순위 검사의 비용을 절반만 뺐다(왕복 대신 편도). 고친 식으로 전부 다시 계산한 결과 미국 5일 평균 신호의 유일한 플러스(연 0.3%)도 −11.0%로 바뀌었다. "
  "이 보고서의 횡단면 숫자는 모두 고친 값이다(8장 표).")
B("결론: 한국은 버림. 미국도 '단독 전략'으로는 버린다. 5일 평균 신호는 회전율을 4분의 1 아래로 줄이는 BRAIN 형태에서만 후보로 남긴다.")

# ------------------------------------------------------------ 2. 투자 가설
H("2. 투자 가설")
B("행동 가설: 상승 추세(200일선 위)에 있는 종목이 단기간 급하게 밀리면, 급하게 판 투자자의 과잉반응이라 평균으로 되돌아온다. 반대편은 급하게 판 투자자다.")
B("예상(실행 전): 단기 반전은 있겠지만 하루~5일짜리라 회전율이 높고 비용이 이익을 먹는다. 200일선 조건은 '추세가 살아 있는 종목'만 골라 되돌림을 키울 것이다.")
B("틀렸다고 판단하는 기준: 비용 뒤 지수를 못 넘거나, 같은 기간 보유한 무작위 진입과 차이가 없거나, 뒤 절반에서 사라지면 버린다.")

# ------------------------------------------------------------ 3. 전략 규칙
H("3. 전략 규칙")
T(["항목", "내용"], [
    ["유니버스(한국)", "매월 말 시가총액 상위 500(60일 평균 거래대금 1억 원 이상), 우선주·스팩 제외, 상장폐지 종목 포함. 다음 달 동안 사용"],
    ["유니버스(미국)", "매월 말 60일 평균 거래대금 상위 1,000, 주가 5달러 이상, ETF 제외"],
    ["볼린저 위치", "z = (종가 − 20일 평균) ÷ 20일 표준편차. z < −2 이면 하단 밴드 아래 마감"],
    ["추세 조건", "종가 > 200일 이동평균"],
    ["진입", "신호 다음 거래일 종가에 매수(수익은 그다음 날부터). 빈자리보다 후보가 많으면 z가 낮은 순"],
    ["청산", "z ≥ 0(중심선 회복) 신호 다음 날 종가, 또는 보유 10거래일째 종가"],
    ["비중", "20자리, 한 자리 5%. 빈자리는 현금(무위험 금리)"],
    ["비용", "편도 한국 0.25%, 미국 0.10%(사고판 금액 기준)"],
    ["벤치마크", "코스피, SPY"],
], widths=[3.2, 13.3])

# ------------------------------------------------------------ 3. 데이터
H("4. 데이터")
B("한국 일봉: quant/ohlc_panel.load() (1999~2026-10, 상장폐지 포함, 액면분할·감자 단절과 단독 급등을 보정·검사)."
  f" 일봉 패널 전체에서 보정한 가격 단절은 {int(CHK.loc['보정건수', 'KR']):,}건이다.")
B("한국 시가총액: MySQL stock_db 의 krx_stock_daily·kor_ohlcv_raw·kor_price_delisted(이미 쌓인 값만, KRX 요청 없음).")
B(f"미국 일봉: MySQL us_price 수정종가. 하루 ±80% 이상 변동 {int(CHK.loc['가격제한폭초과', 'US']):,}건은 데이터 오류로 보고 0 처리. "
  "지금 살아 있는 종목 위주라 상장폐지 종목이 빠져 있다(생존편향).")
B("무위험 금리: FRED 한국 3개월 금리, 미국 3개월 국채.")
P("기준값 점검(비용 식 정정 때 다시 확인)", bold=True, keep=True)
T(["항목", "한국", "미국"], [
    ["유니버스 동일가중 연수익", pc(float(CHK.loc["동일가중_CAGR", "KR"])), pc(float(CHK.loc["동일가중_CAGR", "US"]))],
    ["지수 연수익(직접 계산)", pc(float(CHK.loc["지수_직접_CAGR", "KR"])) + " (코스피)", pc(float(CHK.loc["지수_직접_CAGR", "US"])) + " (SPY)"],
    ["지수 연수익(엔진)", pc(float(CHK.loc["지수_엔진_CAGR", "KR"])), pc(float(CHK.loc["지수_엔진_CAGR", "US"]))],
    ["비용 식 점검(1,000만 원·회전율 1)", "편도 25bp: 100,000원 = 직접 계산 100,000원", "편도 10bp: 40,000원 = 직접 계산 40,000원"],
], widths=[5, 5.7, 5.8], size=7)
P("한국 유니버스 동일가중이 코스피보다 낮은 것은 상장폐지 포함 시가총액 상위 500 동일가중이라서다(다른 항목과 같은 방향). 미국 동일가중은 생존편향 자료다.")
P("데이터 검사", bold=True, keep=True)
T(["항목", "한국", "미국"], [[i, "-" if pd.isna(C1.loc[i, "US"]) and i.startswith("가격제한폭") and False else ("-" if pd.isna(C1.loc[i, "KR"]) else str(C1.loc[i, "KR"])), "-" if pd.isna(C1.loc[i, "US"]) else str(C1.loc[i, "US"])] for i in C1.index if not i.startswith("변동성")], widths=[3.5, 6.5, 6.5], size=7)
P("한국 상위 1위 날(2026-07-31 +19.0%)은 보유 20종목이 전날까지 이틀간 급락한 뒤 하루에 20~30% 반등한 실제 시장 움직임이었다(종목별 가격 확인).")

# ------------------------------------------------------------ 4. 결과
H("5. 결과 표·차트")
P("기본 규칙(1회차)", bold=True, keep=True)
T(["전략", "연수익", "샤프", "최대낙폭", "알파(연)", "알파 t", "이긴 해"],
  perf_rows(S1, ["KR 기본(200일선 위, k=2)", "KR 200일선 조건 없음", "KR 코스피", "US 기본(200일선 위, k=2)", "US 200일선 조건 없음", "US SPY"]),
  widths=[5, 1.8, 1.5, 1.8, 1.8, 1.5, 1.6])
P("보완 후 시장별 최선 후보(3회차)", bold=True, keep=True)
T(["전략", "연수익", "비용 전", "샤프", "최대낙폭", "알파(연)", "알파 t", "이긴 해"],
  perf_rows(R3, ["KR k=2.5, regime=True · 전체", "US H=20 · 전체", "US H=20 + 2일 RSI<10, k=2.0"], gross=True),
  widths=[5, 1.6, 1.6, 1.4, 1.6, 1.6, 1.4, 1.5])
P("표의 regime=True 는 '지수가 200일선 위일 때만 새로 진입', H=20 은 '최대 20거래일 보유'.")
IMG(CH / "1_누적수익.png")
IMG(CH / "2_연도별_초과.png")

# ------------------------------------------------------------ 5. 보완 1회차
H("6. 보완 1회차")
P("기본 실행 결과를 보고 떠오른 보완점 전부:", keep=True)
for t in ["비용을 빼기 전 성과를 같이 봐서 '신호가 약한지, 비용이 큰지' 나누기",
          "진입 깊이 2 → 2.5 → 3 표준편차(덜 사고 더 깊이 빠진 것만)",
          "청산선 z ≥ −0.5 / +1, 최대 보유 5 / 20일",
          "시장 국면: 지수가 200일선 위일 때만 새 진입",
          "보유 중 200일선이 깨지면 손절",
          "무작위 진입 대조를 비용 전으로(무작위는 바로 청산되는 종목이 많아 비용이 과장됨)",
          "매일 순위 검사에서 신호 5일 평균으로 회전율 줄이기"]:
    B(t)
P("결과", bold=True, keep=True)
names = [x for x in G2["전략"] if "무작위" not in x]
T(["설정", "연수익", "비용 전", "샤프", "최대낙폭", "연 거래 수", "건당(비용 전)"],
  [[n, pc(row_of(G2, n)["연수익(CAGR)"]), pc(row_of(G2, n)["비용 전 연수익"]), f2(row_of(G2, n)["샤프"]), pc(row_of(G2, n)["최대낙폭"]),
    f"{row_of(G2, n)['연 거래 수']:.0f}", pc(row_of(G2, n)["건당 평균(비용 전)"], 2)] for n in names]
  + [[n, pc(row_of(G2, n)["연수익(CAGR)"]), "-", f2(row_of(G2, n)["샤프"]), pc(row_of(G2, n)["최대낙폭"]), "-", "-"]
     for n in G2["전략"] if "무작위" in n], widths=[4.6, 1.7, 1.7, 1.4, 1.7, 1.8, 2], size=7)
B("한국은 어떤 설정도 비용 전 연 5.5%를 넘지 못했고 무작위 진입(비용 전 연 2.3%)과 비슷했다. 진입을 깊게(2.5) 하고 시장 국면을 더하면 거래가 줄어 비용 뒤 손실이 −0.7%까지 줄었다.")
B("미국은 비용 전 연 9~12%로 무작위(10.7%)와 거의 같았다. 최대 보유를 20일로 늘린 것이 비용 뒤 연 7.7%로 가장 좋았다.")

# ------------------------------------------------------------ 6. 보완 2회차
H("7. 보완 2회차")
P("2회차 결과를 보고 떠오른 보완점 전부:", keep=True)
for t in ["무작위는 늘 20자리를 다 채워 투자 비중이 달랐음 → 거래 한 건당 수익으로 비교",
          "시장별 최선 후보(한국 2.5표준편차+시장 국면, 미국 최대 20일)를 앞/뒤 절반, 2024년까지로 나눠 보기",
          "비용 2배",
          "단기 과매도 추가 조건: 2일 RSI < 10",
          "매일 순위 검사: 10일 평균까지, 뒤 절반만 따로"]:
    B(t)
P("기간·비용·추가 조건", bold=True, keep=True)
T(["설정", "연수익", "비용 전", "샤프", "알파(연)", "알파 t", "이긴 해"],
  [[n, pc(row_of(R3, n)["연수익(CAGR)"]), pc(row_of(R3, n)["비용 전 연수익"]), f2(row_of(R3, n)["샤프"]),
    pc(row_of(R3, n)["알파(연)"]), f2(row_of(R3, n)["알파 t"]), row_of(R3, n)["이긴 해"]] for n in R3["전략"]],
  widths=[5.6, 1.6, 1.6, 1.4, 1.6, 1.4, 1.5], size=7)
P("건당 비교(비용 전)", bold=True, keep=True)
T(["시장", "구분", "거래 수", "건당 평균", "중앙값", "승률", "평균 보유일"],
  [[r["시장"], r["구분"], f"{r['거래 수']:,}", pc(r["건당 평균"], 2), pc(r["건당 중앙값"], 2), pc(r["승률"]), f2(r["평균 보유일"], 1)] for _, r in T3.iterrows()],
  widths=[1.3, 4.3, 1.8, 2, 2, 1.6, 2], size=7)
B("볼린저 쪽 건당 수익이 높아 보이지만 보유일이 3배 길다. 하루당으로 바꾸면 한국 0.024%(무작위 0.037%), 미국 0.052%(무작위 0.053%)로 차이가 없었다 → 3회차에서 보유일을 똑같이 맞춰 다시 비교.")
B("두 시장 모두 뒤 절반 성과가 앞 절반보다 낮았고, 비용 2배에서 한국 연 −4.3%, 미국 연 4.0%로 떨어졌다.")

# ------------------------------------------------------------ 7. 보완 3회차(최종)
H("8. 보완 3회차(최종 실행)")
P("3회차 결과를 보고 떠오른 보완점 전부:", keep=True)
for t in ["볼린저·무작위 모두 중심선 청산 없이 정확히 5·10·20일 보유로 맞춰 비용 전 건당 수익 비교(차이의 t값)",
          "미국 2일 RSI 결합안을 앞/뒤 절반으로 나눠 보기",
          "매일 순위 신호의 누적 롱숏을 비용 전·후로 그려 뒤 절반의 약해짐 확인"]:
    B(t)
P("같은 보유 기간 무작위 대조(비용 전)", bold=True, keep=True)
T(["시장", "보유일", "볼린저 거래 수", "볼린저 건당", "무작위 건당", "차이", "차이 t"],
  [[r["시장"], r["보유일"], f"{r['볼린저 거래 수']:,}", pc(r["볼린저 건당 평균"], 2), pc(r["무작위 건당 평균"], 2),
    f"{r['차이(건당)'] * 100:+.2f}%p", f2(r["차이 t"])] for _, r in F4.iterrows()], widths=[1.4, 1.4, 2.4, 2.3, 2.3, 2, 1.6], size=8)
B("한국: 5일까지는 반등(+0.22%p)이 있지만 10일부터 사라지고 20일이면 무작위보다 −0.85%p. 왕복 비용 0.5%를 넘는 구간이 없다.")
B("미국: 보유 기간이 길수록 차이가 커지지만(+0.10 → +0.31%p) t값은 2 안팎에 머문다. 생존편향이 볼린저·무작위 양쪽에 같이 들어가 있어 '차이'는 비교적 믿을 만하다.")
P("미국 2일 RSI 결합안 앞/뒤 절반", bold=True, keep=True)
T(["구간", "연수익", "샤프", "최대낙폭", "알파(연)", "알파 t", "이긴 해"],
  [[r["전략"], pc(r["연수익(CAGR)"]), f2(r["샤프"]), pc(r["최대낙폭"]), pc(r["알파(연)"]), f2(r["알파 t"]), r["이긴 해"]] for _, r in H4.iterrows()],
  widths=[5.2, 1.7, 1.4, 1.8, 1.8, 1.5, 1.6], size=8)
P("매일 순위 누적 롱숏: 비용 전(실선)과 고친 비용 뒤(점선)", bold=True, keep=True)
IMG(CH / "v3_횡단면_누적.png")

# ------------------------------------------------------------ 9. 성과 해석
H("9. 성과 해석")
B("가설과 맞았나: 절반만 맞았다. 단기 반전 신호는 실제로 있다(한국·미국 매일 순위 t 4.6·3.9, 한국 5일 보유 +0.22%p). 그러나 비용과 보유 기간 때문에 돈이 되지 않았다.")
B("수익 원천 분해: 비용 전 연율 롱숏(한국 25.1%, 미국 13.6%)은 하루~5일 반전에서 나온다. 같은 보유일의 무작위 진입 대비 차이는 한국 5일만 플러스(+0.22%p)이고 10일부터 사라진다. 길게 들고 있을수록 볼린저 진입의 이점이 없다.")
B("비용: 하루 회전율 39%에서 고친 비용 식(연율 − 4 × 회전율 × 편도 × 252)을 쓰면 한국 비용 뒤 −73.3%. 신호가 비용을 이기려면 편도 비용이 한국 6.4bp, 미국 3.5bp 아래여야 하는데(가정 25bp·10bp), 뒤 절반은 1.4~2.9bp까지 낮아진다.")
B("200일선 조건의 몫: 한국 매일 순위 신호가 7.4bp → 10.0bp로 커져 도움이 됐다. 다만 이벤트 포트폴리오 성과는 그 조건으로도 지수를 넘지 못했다.")
B("쓸 수 있는 조건: 단독 매매로는 안 된다. 다른 신호(가치·저변동)와 합칠 때 진입 시점을 미세 조정하는 보조로, 또는 감쇠·중립화로 회전율을 하루 5~6% 아래로 낮춘 BRAIN 형태로만 의미가 있다.")
P("원래 비용 vs 고친 비용 (매일 순위 롱숏, 연율)", bold=True, keep=True)
T(["회차", "구분", "회전율", "비용 전", "원래 비용 뒤", "고친 비용 뒤", "고친 샤프", "손익분기 편도"],
  [[int(r["회차"]), r["구분"], pc(r["회전율"], 1), pc(r["연율 롱숏(비용 전)"]), pc(r["원래 비용 뒤 연율"]), pc(r["고친 비용 뒤 연율(재실행)"]),
    f2(r["고친 비용 뒤 샤프(재실행)"]),
    (f"{r['연율 롱숏(비용 전)'] / (4 * r['회전율'] * 252) * 1e4:.1f}bp" if r["연율 롱숏(비용 전)"] > 0 else "음수")] for _, r in V2.iterrows()],
  widths=[1.0, 4.6, 1.5, 1.6, 2.0, 2.0, 1.6, 2.2], size=7)
P("손익분기 편도 비용 = 비용 전 연율 ÷ (4 × 회전율 × 252). 재실행 값과 원래 숫자로 직접 계산한 값의 최대 차이는 0.00000007, 비용 전 값 차이는 0이라 바뀐 것은 비용 식뿐이다.")

# ------------------------------------------------------------ 10. 강건성
H("10. 강건성 검증")
P("매일 순위 검사(유니버스 안 200일선 위 종목, 알파 = −z, 상위 10% − 하위 10%, 신호 다음 날 진입)", bold=True, keep=True)
T(["구분", "일평균(bp)", "샤프", "t값", "평균 IC", "IC t", "일 회전율", "비용 뒤 연율"],
  [[i, f2(r["일평균 롱숏(bp)"], 1), f2(r["롱숏 샤프"]), f2(r["t값"]), f2(r["평균 IC"], 3), f2(r["IC t"]), pc(r["상위 분위 일 회전율"], 0),
    pc(r["비용 25bp 뒤 연율"] if np.isfinite(r.get("비용 25bp 뒤 연율", np.nan)) else r["비용 10bp 뒤 연율"])] for i, r in X3.iterrows()],
  widths=[4.2, 1.6, 1.3, 1.3, 1.5, 1.3, 1.6, 1.9], size=7)
B("200일선 조건은 한국 매일 순위 신호를 키웠다(일평균 7.4bp → 10.0bp). 이벤트 포트폴리오에서도 조건이 없으면 한국 연 −23.4%로 더 나빴다.")
B("한국 매일 순위 신호는 뒤 절반에서 2.3bp(t 0.8)로 줄었다. 미국은 2.3~2.4bp(t 1.1)로 남지만 비용 10bp를 넘지 못한다(뒤 절반 비용 뒤 −13.1%·−16.3%).")
B("5일 평균은 회전율을 39% → 23%로 낮춰 미국 비용 뒤 연율을 −24.8% → −11.0%로 줄였지만 여전히 손실이다(손익분기 편도 5.1bp). BRAIN 후보는 회전율을 훨씬 더 낮춘 형태로만 남긴다.")
B("파라미터 주변값(진입 2~3, 청산 −0.5~+1, 보유 5~20일) 어디에서도 한국은 비용 뒤 플러스가 안정적으로 나오지 않았다.")

# ------------------------------------------------------------ 9. 한계
H("11. 한계")
B("미국 us_price 는 상장폐지 종목이 빠져 있어 절대 수익은 부풀려져 있다. 무작위 대조와의 차이로만 판단했다.")
B("보유 중 비중은 매일 5%로 둔다고 가정했고, 가격 변동에 따른 비중 재조정 비용은 넣지 않았다.")
B("진입·청산은 종가 기준이다. 실제로는 종가 동시호가 체결 가능 여부와 시장 충격이 더해진다.")
B("한국 유니버스는 시가총액 상위 500으로, 소형주의 더 큰 반등·더 큰 비용은 보지 않았다.")
B("업종 정보는 쓰지 않았다(업종 전체가 빠진 날의 하단 이탈과 개별 종목 이탈을 구분하지 않음).")

# ------------------------------------------------------------ 10. 결론
H("12. 결론")
B("한국: 볼린저 하단 평균회귀(200일선 위)는 버림. 5일 안의 작은 반등(+0.2%p)은 있으나 왕복 비용보다 작고, 10일 이후에는 무작위보다 못하다.")
B("미국: 무작위보다 건당 +0.1~0.3%p 높지만 t값이 2 안팎이고 뒤 절반 알파가 마이너스라 단독 전략으로는 버림. 매일 순위 형태도 고친 비용 뒤 연 −10~−25%.")
B("남기는 것: 매일 순위 형태의 −z 신호(5일 평균)는 회전율을 4분의 1 아래로 줄이는 BRAIN 형태에서만 후보로 두고, '200일선 위' 조건이 하단 이탈 되돌림을 키운다는 관찰을 남긴다. 로컬 비용 뒤 플러스 근거는 없다.")

# ------------------------------------------------------------ 11. BRAIN
H("13. BRAIN 수식 후보 (미국, 일간·횡단면, 제출하지 않음)")
P("설정 제안: 지역 USA, 유니버스 TOP1000, 지연 1, 중립화 하위업종(SUBINDUSTRY), 절단 0.05. 이 보고서의 매일 순위 검사와 같은 구조다.")
T(["#", "수식", "의도"], [
    ["1", "z = (close - ts_mean(close, 20)) / ts_std_dev(close, 20);\ntrade_when(close > ts_mean(close, 200), -ts_mean(z, 5), -1)",
     "200일선 위 종목만, 볼린저 위치 5일 평균의 반대. 감쇠 0"],
    ["2", "1번 + 감쇠(decay) 5", "회전율 23% → 더 낮추기(고친 비용 뒤 −11.0%라 손익분기 편도 5.1bp까지 회전율을 줄여야 함)"],
    ["3", "z = (close - ts_mean(close, 20)) / ts_std_dev(close, 20);\ngroup_neutralize(-ts_mean(z, 5) * (close > ts_mean(close, 200)), subindustry)",
     "업종 전체가 빠진 것과 종목만 빠진 것을 구분(이번 검증의 한계 보완)"],
    ["4", "-rank(ts_mean(z, 5)) * rank(ts_mean(volume, 5) / ts_mean(volume, 60))", "거래량이 늘며 밀린 종목의 되돌림이 더 큰지(검증 안 됨, 탐색용)"],
], widths=[0.8, 9.7, 6], size=7)
P("주의: 이 보고서에서 미국 매일 순위 신호는 뒤 절반(2013년 이후) t 1.1로 약했고 고친 비용 뒤에는 손실이었다. 그래서 2·3번처럼 회전율과 업종을 다룬 형태가 우선이며, BRAIN 에서 회전율이 하루 10% 아래로 맞춰진 설정만 의미가 있다.")

doc.save(OUT)
from jobkit.common import to_pdf  # noqa: E402
to_pdf(OUT)
print("저장:", OUT)
