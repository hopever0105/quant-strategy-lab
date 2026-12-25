# -*- coding: utf-8 -*-
"""보고서: results/ → 보고서_초안.docx / 최종이면 레버리지_적립식_브레이크_검증_보고서.docx (+ PDF)
python build_report.py [최종]"""
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FINAL = len(sys.argv) > 1 and sys.argv[1] == "최종"
OUT = HERE / ("레버리지_적립식_브레이크_검증_보고서.docx" if FINAL else "보고서_초안.docx")
NAVY = "1F3864"
rd = lambda f, **k: pd.read_csv(RES / f, **k)

VAL, MAIN, SW, SEN = rd("validate_synthetic.csv"), rd("v_main.csv"), rd("v_sweep.csv"), rd("v_sensitivity.csv")
EV, TP, TX, E1 = rd("v_peak_events.csv"), rd("v_tripod.csv"), rd("v_after_tax.csv"), rd("v_exp1.csv")
YR = rd("v_yearly.csv", index_col=0)
EQ = rd("v_equity.csv", index_col=0, parse_dates=True)
XS, XB, OOS = rd("x_summary.csv"), rd("x_by_index.csv"), rd("x_sp_1950_1989.csv")
PR = 6000.0  # 만 원


def man(x):
    return "-" if x is None or not np.isfinite(x) else f"{x / 1e4:,.0f}"


def pc(x, d=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def f2(x, d=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def g(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    return df[m].iloc[0]


# ------------------------------------------------------------ 차트
real = pd.read_pickle((Path(os.environ.get("QUANT_HOME", "quant")) / "cache" / "leverage_brake.pkl"))["real"]
sys.path.insert(0, str(HERE))
import data as LD  # noqa: E402

D = LD.load()
f = LD.index_frame(D, "^NDX", "QQQ", LD.DIV_BEFORE_QQQ)
fig, ax = plt.subplots(figsize=(10, 3.6))
for tk, L, col in [("QQQ", 1, "#7f7f7f"), ("QLD", 2, "#1f4e79"), ("TQQQ", 3, "#c55a11")]:
    a = real[tk].dropna()
    a = a[a.index >= pd.Timestamp("2010-02-12")]
    s = (1 + LD.synth(f, L)).cumprod().reindex(a.index)
    ax.plot(a.index, a / a.iloc[0], color=col, lw=1.6, label=f"실제 {tk}")
    ax.plot(s.index, s / s.iloc[0], color=col, lw=1, ls="--", label=f"합성 {L}배")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.grid(alpha=.3)
ax.legend(fontsize=8, ncol=3)
ax.set_title("합성 1·2·3배와 실제 ETF (2010-02 = 1)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig1_synthetic.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
for c, col in [("1배 보유", "#7f7f7f"), ("3배 보유", "#c00000"), ("3배 + 250일선", "#1f4e79"), ("3단 감속", "#70ad47")]:
    ax.plot(EQ.index, EQ[c], label=c, color=col, lw=1.3)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.grid(alpha=.3)
ax.legend(fontsize=9)
ax.set_title("나스닥100 기준 한 번에 넣었을 때 누적 (1990-01 = 1, 비용·차입비용 반영)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig2_equity.png", dpi=160)
plt.close(fig)

m3 = MAIN[(MAIN["실험"] == "③ 브레이크") & (MAIN["상품"] == "3배(TQQQ)")].sort_values("원금 미달 확률")
base3 = g(MAIN, 실험="② 무조건 적립", 상품="3배(TQQQ)")
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.barh(range(len(m3)), m3["원금 미달 확률"] * 100, color="#1f4e79")
ax.axvline(base3["원금 미달 확률"] * 100, color="#c00000", ls="--", lw=1.2, label=f"브레이크 없음 {base3['원금 미달 확률'] * 100:.1f}%")
ax.set_yticks(range(len(m3)))
ax.set_yticklabels(m3["규칙"].str.replace("−", "-"), fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("10년 적립 뒤 원금 미달 확률 (%)")
ax.legend(fontsize=8)
ax.grid(alpha=.3, axis="x")
ax.set_title("3배 적립 + 브레이크 21종: 원금 미달 확률 (나스닥100, 323개 구간)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig3_brakes.png", dpi=160)
plt.close(fig)

ma = SW[SW["종류"] == "이동평균 일수"]
oo = OOS[(OOS["상품"] == "3배") & OOS["규칙"].str.contains("이동")].copy()
oo["n"] = oo["규칙"].str.extract(r"(\d+)").astype(int)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(ma["값"], ma["원금 미달 확률"] * 100, marker="o", ms=3, color="#1f4e79", label="나스닥100 1990~2026")
ax.plot(oo["n"], oo["원금 미달 확률"] * 100, marker="s", ms=5, color="#c55a11", label="S&P500 1950~1999 (표본 밖)")
ax.axvspan(225, 275, color="#70ad47", alpha=.15)
ax.set_xlabel("이동평균 일수")
ax.set_ylabel("원금 미달 확률 (%)")
ax.grid(alpha=.3)
ax.legend(fontsize=9)
ax.set_title("3배 적립: 이동평균 일수를 바꾸면 (초록 = 225~275일)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig4_ma_sweep.png", dpi=160)
plt.close(fig)

xb = XB[XB["상품"].isin(["1배", "3배"])]
order = ["나스닥100", "S&P500", "다우", "러셀2000", "독일DAX", "영국FTSE", "닛케이225", "항셍", "상해종합", "코스피", "코스닥"]
cases = [("1배", "브레이크 없음", "1배 그냥 적립", "#7f7f7f"), ("3배", "브레이크 없음", "3배 그냥 적립", "#c00000"),
         ("3배", "250일선", "3배 + 250일선", "#1f4e79"), ("3배", "3단 감속(VIX)", "3단 감속", "#70ad47")]
fig, ax = plt.subplots(figsize=(10.5, 3.8))
wd = 0.2
for i, (p, r, nm, col) in enumerate(cases):
    vals = [xb[(xb["이름"] == o) & (xb["상품"] == p) & (xb["규칙"] == r)]["원화 원금 미달 확률"].iloc[0] * 100 for o in order]
    ax.bar(np.arange(len(order)) + (i - 1.5) * wd, vals, wd, color=col, label=nm)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, fontsize=8)
ax.set_ylabel("원금 미달 확률 (%)")
ax.grid(alpha=.3, axis="y")
ax.legend(fontsize=8, ncol=4)
ax.set_title("지수 11개, 원화 기준 10년 적립 원금 미달 확률 (1990~, 지수마다 시작 다름)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig5_indices.png", dpi=160)
plt.close(fig)

yy = YR.copy()
fig, ax = plt.subplots(figsize=(10, 3))
diff = (yy["3배 + 250일선"] - yy["3배 보유"]) * 100
ax.bar(yy.index, diff.clip(-150, 150), color=["#1f4e79" if v > 0 else "#c00000" for v in diff])
ax.axhline(0, color="k", lw=.6)
ax.set_ylabel("%p")
ax.grid(alpha=.3, axis="y")
ax.set_title("연도별: 3배 + 250일선 - 3배 보유 (±150%p에서 자름)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig6_yearly.png", dpi=160)
plt.close(fig)

# ------------------------------------------------------------ 문서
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
    if lv == 1 and doc.paragraphs and doc.paragraphs[-1].text == "" and not doc.paragraphs[-1]._element.xpath(".//w:drawing"):
        e = doc.paragraphs[-1]._element  # 표 뒤 빈 줄이 다음 쪽으로 넘어가 빈 쪽이 생기는 것 방지
        e.getparent().remove(e)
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


def P(text, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    p.paragraph_format.space_after = Pt(4)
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


def IMG(fn, w=16.5):
    doc.add_picture(str(RES / fn), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


q1, q2, q3 = (g(MAIN, 실험="② 무조건 적립", 상품=p) for p in ("1배(QQQ)", "2배(QLD)", "3배(TQQQ)"))
b250 = g(MAIN, 실험="③ 브레이크", 상품="3배(TQQQ)", 규칙="250일선")
b200 = g(MAIN, 실험="③ 브레이크", 상품="3배(TQQQ)", 규칙="200일선")
b250_2 = g(MAIN, 실험="③ 브레이크", 상품="2배(QLD)", 규칙="250일선")
bx = g(MAIN, 실험="③ 브레이크", 상품="3배(TQQQ)", 규칙="50일선 > 200일선")
bdd = g(MAIN, 실험="③ 브레이크", 상품="3배(TQQQ)", 규칙="52주 고점 −15% 이내")
bv = g(MAIN, 실험="③ 브레이크", 상품="3배(TQQQ)", 규칙="VIX 25 미만")
bB = g(MAIN, 실험="③ 브레이크 · 재진입 방식 B", 상품="3배(TQQQ)", 규칙="250일선")
tp = g(TP, **{"구간 처리": "−5~+1% 직전 상태 유지", "체결": "신호 당일 종가"})
tp2 = g(TP, **{"구간 처리": "−5~+1% 직전 상태 유지", "체결": "다음 날 종가"})
o3n = g(OOS, 상품="3배", 규칙="브레이크 없음")
o3a = g(OOS, 상품="3배", 규칙="250일선")
o3b = g(OOS, 상품="3배", 규칙="200일선")
o3d = g(OOS, 상품="3배", 규칙="52주 고점 −15% 이내")
xs = XS.set_index(["규칙", "상품"])
won = int((YR["3배 + 250일선"] > YR["3배 보유"]).sum())

t = doc.add_paragraph()
r = t.add_run("레버리지 ETF 적립식, 브레이크를 걸면 안전한가")
r.bold = True
r.font.size = Pt(18)
r.font.color.rgb = RGBColor.from_string(NAVY)
P("나스닥100 1·2·3배 10년 적립 323개 구간 · 브레이크 21종 · 3단 감속 · 지수 11개 원화 기준 · S&P500 1950~1999 표본 밖")

H("1. 요약")
B(f"브레이크 없이 3배를 10년 적립하면 원금 6,000만 원 기준 중간값 {man(q3['중간값'])}만 원이지만, 원금 미달 확률 {pc(q3['원금 미달 확률'])}, "
  f"최악 {man(q3['최악'])}만 원이었다(1배 {pc(q1['원금 미달 확률'])}).")
B(f"나스닥100이 250일 이동평균선 아래로 내려가면 전부 현금으로 바꾸는 규칙을 더하면, 3배 원금 미달 확률이 {pc(b250['원금 미달 확률'])}, "
  f"하위 10% 잔고 {man(b250['하위 10%'])}만 원, 중간값 {man(b250['중간값'])}만 원이 됐다. 세후(22%, 연 250만 원 공제)에도 원금 미달 0%였다.")
B(f"다만 250일이 특별한 숫자는 아니다. 200일선은 {pc(b200['원금 미달 확률'])}, 150일선은 "
  f"{pc(g(MAIN, 실험='③ 브레이크', 상품='3배(TQQQ)', 규칙='150일선')['원금 미달 확률'])}로 크게 나빠졌다. 원금 미달 구간은 모두 1990년대에 시작해 닷컴버블 붕괴와 2008년을 지나 2002~2010년에 끝난 구간이다. "
  f"S&P500 1950~1999(표본 밖)에서는 150~250일이 모두 비슷하게 좋았다(3배 {pc(o3n['원금 미달 확률'])} → 200일선 {pc(o3b['원금 미달 확률'])}, 250일선 {pc(o3a['원금 미달 확률'])}).")
B(f"VIX 단독 브레이크(25 미만일 때만 보유)는 3배 원금 미달 확률을 {pc(bv['원금 미달 확률'])}로 오히려 높였다. 단기선(50일)·RSI 50은 매매가 연 17~28회로 수익을 깎았다.")
B(f"3단 감속(상승장 3배, 흔들리면 1.5배, 하락+공포면 현금)은 원금 미달 {pc(tp['원금 미달 확률'])}로 250일선 하나({pc(b250['원금 미달 확률'])})와 비슷했고, "
  f"중간값은 {man(tp['중간값'])}만 원으로 더 낮았다(250일선 {man(b250['중간값'])}만 원). 3배에서 내려온 {int(tp['감속·현금 전환 횟수'])}번 중 {int(tp['헛수고 횟수'])}번은 그냥 3배로 들고 있는 편이 나았다.")
B(f"현금으로 나왔던 돈을 재진입 때 다시 넣지 않고 새 납입금만 넣으면(재진입 방식 B), 돈 대부분이 현금에 남아 3배 + 250일선 중간값이 {man(bB['중간값'])}만 원으로 떨어졌다.")
B(f"이 결과는 나스닥100에서만 강하다. 원화 기준 지수 11개에서 3배 + 250일선의 원금 미달 확률 중앙값은 "
  f"{pc(xs.loc[('250일선', '3배'), '원금 미달 확률 중앙값(원화)'])}(1배 그냥 적립 {pc(xs.loc[('브레이크 없음', '1배'), '원금 미달 확률 중앙값(원화)'])})였다.")
P("결론: 장기 이동평균선 브레이크는 레버리지 적립의 꼬리 위험을 줄이는 효과가 실제로 있다(다른 시대 S&P500에서도 확인). "
  "그러나 '원금 미달 5%'는 나스닥100이라는 한 지수와 250일이라는 한 숫자가 겹친 결과다. 다른 시장에서는 레버리지 없이 1배로 적립하는 쪽이 더 안전했다.", bold=True)

H("2. 전략 규칙")
H("2.1 상품과 적립 방식", 2)
T(["항목", "규칙"], [
    ["상품", "나스닥100 지수 일간 수익(+ 배당)으로 1·2·3배를 합성: L × (지수 + 배당) − (L − 1) × (단기금리 + 0.4%) − 보수(1배 0.20%, 2·3배 0.95%)"],
    ["적립", "매달 첫 거래일 종가에 50만 원, 120개월(원금 6,000만 원), 끝난 다음 달 첫 거래일에 평가"],
    ["구간", "1990-01부터 한 달씩 밀어 만든 10년 구간 323개 전부. 결과는 중간값·하위 10%·최악·원금 미달 확률"],
    ["브레이크", "신호가 꺼지면 보유 전부와 새 납입금을 현금(미국 단기국채 금리)으로, 신호가 켜지면 전부 다시 레버리지로(재진입 방식 A)"],
    ["재진입 방식 B", "현금으로 나온 돈은 끝까지 현금. 신호가 켜져 있을 때 넣은 새 돈만 레버리지"],
    ["체결·비용", "신호는 그날 종가로 정하고 그 종가에 체결(다음 날 수익부터 반영), 편도 0.1%. 다음 날 종가 체결은 민감도로"],
    ["세후", "해외주식 양도소득세 22%, 연 250만 원 공제, 상품별 이동평균 단가, 해가 바뀐 뒤 첫 거래 때 납부, 마지막 날 전부 팔아 정산"],
    ["통화", "나스닥100 실험은 환율을 무시(달러 값을 원으로 읽음). 9장 확장은 원화 환산"],
], widths=[2.6, 13.9])
H("2.2 브레이크 21종 (모두 나스닥100 지수 기준)", 2)
T(["분류", "규칙 (참이면 레버리지 보유, 거짓이면 현금)"], [
    ["이동평균", "지수 > 50·100·150·200·250·300일 이동평균 / 월말 종가 > 10개월 평균(월말에만 판단) / 250일선 위 + 250일선이 20일 전보다 높음"],
    ["이평선 배열", "50일선 > 200일선"],
    ["추세", "12개월 수익 > 0"],
    ["낙폭", "52주 최고가 대비 −15% 이내 / −10% 이내"],
    ["공포", "VIX < 25 / VIX < 30"],
    ["변동성", "보유 비중 = 20% ÷ 최근 20일 지수 변동성(최대 100%)"],
    ["단기 모멘텀", "RSI(14) ≥ 50"],
    ["과열", "지수가 200일선보다 20% 넘게 높으면 현금"],
    ["금리", "장단기 금리차(10년 − 3개월) < 0이면 현금"],
    ["조합", "250일선 위 그리고 VIX < 30 / 200일선 위 그리고 VIX < 40"],
    ["비교", "250일선을 지수가 아니라 레버리지 상품 자체 가격에 적용"],
], widths=[2.6, 13.9])
H("2.3 3단 감속", 2)
T(["상태", "조건 (나스닥100 지수, VIX 10일 평균)", "비중"], [
    ["상승", "250일선보다 1% 이상 위, VIX 28 미만, 52주 고점 대비 낙폭 9% 이내", "3배 100%"],
    ["상승인데 위험 증가", "250일선보다 1% 이상 위인데 VIX 또는 낙폭 조건 중 하나라도 벗어남", "1배 50% + 2배 50%"],
    ["하락", "250일선보다 5% 이상 아래, VIX 18 미만", "1배 50% + 2배 50%"],
    ["하락 + 공포", "250일선보다 5% 이상 아래, VIX 18 이상", "현금"],
    ["그 사이", "250일선 −5% ~ +1%: 직전 상태 유지(기본) / 1.5배(비교)", "-"],
], widths=[3, 9.5, 4])

H("3. 데이터와 합성 검증")
T(["항목", "출처·처리"], [
    ["지수", "야후 일봉: 나스닥100 1985-10~, S&P500 1927~, 그 밖의 9개 지수(다우·러셀2000·코스피·코스닥·닛케이225·항셍·상해종합·영국FTSE·독일DAX)"],
    ["배당", "나스닥100은 QQQ 수정종가 ÷ 종가로 구한 배당락일 수익(1999~), 그 전은 연 0.6%. 다른 지수는 배당 제외"],
    ["금리", "미국 13주 국채(^IRX), 각국 3개월 금리(FRED, 월 → 다음 달부터 사용)"],
    ["VIX·금리차·신용 스프레드·금융여건지수", "야후·FRED, 발표 시차 반영"],
    ["환율", "FRED 연준 환율(1971~), 유로 이전은 마르크"],
    ["실제 ETF", "QQQ·QLD·TQQQ·SPY·SSO·UPRO 수정종가(검증용)"],
], widths=[4.5, 12])
rows = [[r["상품"], f"{r['시작']}~", pc(r["실제 연수익률"]), pc(r["합성 연수익률"]), f2(r["차이(%p)"]), f2(r["일간 상관"], 3), f2(r["누적 합성÷실제"], 3)]
        for _, r in VAL.iterrows()]
T(["상품", "기간", "실제 연수익률", "합성 연수익률", "차이(%p)", "일간 상관", "누적 합성÷실제"], rows, widths=[2, 2.5, 2.3, 2.3, 1.8, 1.8, 2.3])
IMG("fig1_synthetic.png")
P("합성은 실제와 연 0.4%p 안에서 맞았다. 차입비용을 빼고 합성하면 3배 연수익률이 "
  f"{pc(g(MAIN, 실험='② 참고: 차입비용 빼먹은 합성', 상품='3배(TQQQ)')['연수익률'])}로 {pc(q3['연수익률'])}보다 7%p 넘게 부풀려진다. 1990년대 단기금리가 5% 안팎이었기 때문이다.")

H("4. 결과 ① 1배 적립: 언제 사느냐")
rows = [[r["방법"], pc(r["기준 대비 중간값"]), pc(r["기준 대비 평균"]), pc(r["기준보다 나은 구간 비율"], 0)] for _, r in E1.iterrows()]
T(["방법 (기준: 매달 첫 거래일 종가 매수)", "10년 뒤 잔고 차이(중간값)", "평균", "기준보다 나은 구간"], rows, widths=[7, 3.5, 2.5, 3.5])
B("매달 가장 싼 날에만 사는 불가능한 경우도 10년 뒤 잔고가 4% 남짓 많을 뿐이다. 반대로 매달 가장 비싼 날에만 사도 4% 적다.")
B("현금을 모았다가 사는 방법(1년 모아 한 번에, 200일선 아래·VIX 25 초과·RSI 30 이하까지 기다리기)은 모두 기준보다 못했다. 오르는 자산에서 현금으로 기다리는 기간이 비용이다.")

H("5. 결과 ② 브레이크 없이 적립")
rows = []
for nm, r in [("1배", q1), ("2배", q2), ("3배", q3)]:
    rows.append([nm, man(r["중간값"]), man(r["하위 10%"]), man(r["최악"]), pc(r["원금 미달 확률"]), str(r["최악 구간 시작"]), pc(r["연수익률"]), pc(r["최대낙폭"], 0)])
T(["상품", "중간값(만 원)", "하위 10%", "최악", "원금 미달 확률", "최악 구간 시작", "1990~ 연수익률(거치)", "최대 낙폭"], rows, widths=[1.5, 2.2, 2, 1.8, 2.2, 2.3, 2.5, 2])
P("레버리지를 올리면 중간값은 커지지만 꼬리가 무너진다. 3배는 하루 −10%, +10%가 이어지면 −30%, +30%가 돼 0.7 × 1.3 = 0.91, 즉 9%가 사라진다(1배는 1%). "
  "이 변동성 손실 때문에 2000~2002년 같은 긴 하락을 지나면 3배는 거의 0이 된다.")
rows = [[r["투자일"], r["규칙"], r["바닥 잔고(만 원)"], r["바닥 날짜"], r["3년 뒤(만 원)"], r["2026-11 잔고(만 원)"], r["원금 회복일"]] for _, r in EV.iterrows()]
T(["고점에 1,000만 원", "규칙", "바닥(만 원)", "바닥 날짜", "3년 뒤", "2026-11", "원금 회복"], rows, widths=[2.5, 2.8, 2, 2.2, 1.8, 2, 2.4])

H("6. 결과 ③ 브레이크 21종")
IMG("fig3_brakes.png")
rows = []
for L in ("2배(QLD)", "3배(TQQQ)"):
    base = g(MAIN, 실험="② 무조건 적립", 상품=L)
    rows.append([L[:2], "브레이크 없음", man(base["중간값"]), man(base["하위 10%"]), pc(base["원금 미달 확률"]), pc(base["연수익률"]), pc(base["최대낙폭"], 0), "-"])
    for _, r in MAIN[(MAIN["실험"] == "③ 브레이크") & (MAIN["상품"] == L)].iterrows():
        rows.append([L[:2], r["규칙"], man(r["중간값"]), man(r["하위 10%"]), pc(r["원금 미달 확률"]), pc(r["연수익률"]), pc(r["최대낙폭"], 0), f2(r["전환(연)"], 1)])
T(["상품", "규칙", "중간값(만 원)", "하위 10%", "원금 미달", "1990~ 연수익률", "최대 낙폭", "전환(연)"], rows,
  widths=[1.1, 5.6, 1.9, 1.7, 1.6, 1.9, 1.6, 1.4], size=7)
B(f"꼬리를 가장 잘 막은 것은 장기 추세 계열이었다: 250일선, 10개월선, 50일선 > 200일선, 52주 고점 −15%. 3배 기준 원금 미달 2.5~4.6%, 하위 10%가 원금을 넘거나 근처였다.")
B(f"52주 고점 −15%는 중간값 {man(bdd['중간값'])}만 원으로 가장 높았지만, 9·10% 같은 촘촘한 기준은 정상 조정에도 자주 빠져 나빠졌다(−10%: 원금 미달 "
  f"{pc(g(MAIN, 실험='③ 브레이크', 상품='3배(TQQQ)', 규칙='52주 고점 −10% 이내')['원금 미달 확률'])}).")
B("VIX 단독, 과열도, 장단기 금리 역전은 브레이크 없음과 비슷하거나 나빴다. VIX는 폭락 뒤에 높아지고 반등 초반까지 높게 남아, 바닥에서 팔고 반등을 놓친다.")
B("변동성 맞추기는 결과가 좋았지만 비중을 매일 바꿔 전환이 연 117회였다(비용 0.1% 반영 후 수치).")
rows = []
for _, r in TX.iterrows():
    rows.append([r["상품"], r["규칙"], man(r["중간값"]), man(r["하위 10%"]), man(r["최악"]), pc(r["원금 미달 확률"]), f"{r['평균 세금(만 원)']:,.0f}"])
T(["상품", "규칙", "세후 중간값(만 원)", "세후 하위 10%", "세후 최악", "세후 원금 미달", "평균 세금(만 원)"], rows, widths=[2, 4.5, 2.4, 2.2, 1.8, 2, 2])
rows = []
for _, r in MAIN[MAIN["실험"] == "③ 브레이크 · 재진입 방식 B"].iterrows():
    a = g(MAIN, 실험="③ 브레이크", 상품=r["상품"], 규칙=r["규칙"])
    rows.append([r["상품"][:2], r["규칙"], man(a["중간값"]), man(r["중간값"]), pc(a["원금 미달 확률"]), pc(r["원금 미달 확률"])])
T(["상품", "규칙", "중간값: 전액 재진입(A)", "중간값: 새 돈만(B)", "원금 미달 A", "원금 미달 B"], rows, widths=[1.5, 5, 2.8, 2.8, 2.2, 2.2])
P("재진입할 때 현금으로 나와 있던 돈을 다시 넣지 않으면 효과가 사라진다. 브레이크는 '빠졌다가 전부 다시 들어가는 것'까지가 한 세트다.")

H("7. 결과 ④ 3단 감속")
rows = []
for _, r in TP.head(4).iterrows():
    rows.append([r["구간 처리"], r["체결"], man(r["중간값"]), man(r["하위 10%"]), pc(r["원금 미달 확률"]), pc(r["연수익률"]), f2(r["샤프"]), pc(r["최대낙폭"], 0),
                 f2(r["평균 레버리지"]), f"{int(r['헛수고 횟수'])}/{int(r['감속·현금 전환 횟수'])}"])
rows.append(["비교: 3배 + 250일선", "신호 당일 종가", man(b250["중간값"]), man(b250["하위 10%"]), pc(b250["원금 미달 확률"]), pc(b250["연수익률"]), f2(b250["샤프"]),
             pc(b250["최대낙폭"], 0), "-", "-"])
T(["−5~+1% 구간", "체결", "중간값(만 원)", "하위 10%", "원금 미달", "연수익률", "샤프", "최대 낙폭", "평균 레버리지", "헛수고/감속"], rows,
  widths=[3, 2.2, 1.8, 1.6, 1.5, 1.5, 1.1, 1.5, 1.5, 1.5], size=7)
rows = [[r["구간 처리"].replace("민감도 ", ""), man(r["중간값"]), man(r["하위 10%"]), pc(r["원금 미달 확률"]), pc(r["연수익률"]), pc(r["최대낙폭"], 0)]
        for _, r in TP.iloc[4:].iterrows()]
T(["파라미터 (기본 VIX 28/18, 낙폭 9%, 250일)", "중간값(만 원)", "하위 10%", "원금 미달", "연수익률", "최대 낙폭"], rows, widths=[5.5, 2.3, 2, 2, 2, 2])
B(f"감속을 더해도 250일선 하나보다 낫지 않았다. 낙폭 기준 9%가 너무 촘촘해서 3배에서 자주 내려왔다. 12~15%로 넓히면 원금 미달 0%, 중간값 2.6~2.7억 원으로 좋아진다(결과를 본 뒤의 조정이라 참고만).")
B(f"3배에서 내려온 {int(tp['감속·현금 전환 횟수'])}번 중 {int(tp['헛수고 횟수'])}번은 그대로 3배를 들고 있는 편이 나았다. 대부분은 보험료이고, 소수의 큰 하락(2000·2008·2022) 회피가 전체 결과를 만든다.")
B(f"다음 날 종가에 체결하면(한국에서 미국 마감을 보고 다음 장에 사는 경우) 오히려 결과가 좋아졌다(중간값 {man(tp2['중간값'])}만 원). 체결 하루 차이로 결과가 크게 흔들린다는 뜻이다.")

H("8. 강건성 검증")
IMG("fig4_ma_sweep.png")
B("나스닥100에서는 220~260일만 원금 미달 0~5%이고, 150·200·300일은 약 10~27%로 뛰었다. 결과가 일수에 민감하다. 원금 미달 구간이 모두 2002~2010년에 끝나는(닷컴버블과 2008년을 지난) 구간이라, 사실상 하락장 두 번에서 몇 주 빨리 빠졌느냐가 숫자를 정한다.")
B(f"S&P500 1950~1999(이 실험이 처음 보는 기간)에서는 150~250일이 모두 원금 미달 1.7~6.9%로, 브레이크 없음 {pc(o3n['원금 미달 확률'])}보다 크게 나았다. "
  f"'장기선 브레이크가 꼬리를 줄인다'는 표본 밖에서도 맞지만, '250일이 최적'은 맞지 않았다. 52주 −15%는 표본 밖에서 효과가 없었다({pc(o3d['원금 미달 확률'])}).")
rows = [[r["체결"], f"{r['편도 비용'] * 100:.1f}%", man(r["중간값"]), man(r["하위 10%"]), pc(r["원금 미달 확률"]), pc(r["연수익률"])] for _, r in SEN.iterrows()]
T(["체결 (3배 + 250일선)", "편도 비용", "중간값(만 원)", "하위 10%", "원금 미달", "연수익률"], rows, widths=[6.5, 1.8, 2.2, 2, 2, 2])
P("첫 세 줄은 그날 수익을 보고 그날 비중을 정한 잘못된 계산이다. 연 77%가 나온다. 이동평균 신호를 쓸 때 체결일을 하루만 잘못 맞춰도 이런 숫자가 나온다는 것을 보여 주려고 남겼다.")
IMG("fig6_yearly.png")
P(f"한 해씩 끊어 보면 3배 + 250일선이 그냥 3배보다 나았던 해는 {won}/{len(YR)}년뿐이다. 나머지 해는 조정 때 빠졌다 다시 들어가며 조금씩 덜 벌었고, "
  "2000~2002·2008·2022년처럼 3배를 80~99% 잃는 해를 피해 10년 누적에서 앞섰다.")

H("9. 확장: 지수 11개, 원화 기준, 지표 섞기")
IMG("fig5_indices.png")
rows = []
for (rule, prod) in [("브레이크 없음", "1배"), ("브레이크 없음", "2배"), ("브레이크 없음", "3배"), ("200일선", "3배"), ("250일선", "2배"), ("250일선", "3배"),
                     ("10개월선", "2배"), ("10개월선", "3배"), ("50일선 > 200일선", "3배"), ("52주 고점 −15% 이내", "3배"), ("3단 감속(VIX)", "3배"),
                     ("3단 감속(그 지수 변동성)", "3배"), ("섞기: 250일선 + 신용 스프레드 급등 아님", "2배"), ("섞기: 250일선 + 신용 스프레드 급등 아님", "3배"),
                     ("섞기: 250일선 + 금융여건지수 0 이하", "3배"), ("섞기: 250일선 + 변동성 맞추기", "2배"), ("섞기: 250일선 + 변동성 맞추기", "3배"),
                     ("섞기: 50>200 그리고 52주 −15% 이내", "3배"), ("섞기: 50>200 또는 52주 −15% 이내", "3배"),
                     ("섞기: 세 신호 투표(250일선·50>200·−15%) 비중", "3배"), ("섞기: 3단 감속 + 신용 스프레드 급등이면 현금", "3배")]:
    r = xs.loc[(rule, prod)]
    rows.append([rule.replace("섞기: ", "섞기 · "), prod, pc(r["원금 미달 확률 중앙값(원화)"]), f"{r['하위 10% 중앙값(원화, 만 원)']:,.0f}",
                 f"{r['중간값 중앙값(원화, 만 원)']:,.0f}", f2(r["샤프 중앙값"]), r.get("무조건 적립보다 원금 미달 낮은 지수", "-") if isinstance(r.get("무조건 적립보다 원금 미달 낮은 지수"), str) else "-"])
T(["규칙", "상품", "원금 미달(중앙값)", "하위 10%(만 원)", "중간값(만 원)", "샤프", "그냥 적립보다 원금 미달 낮은 지수"], rows,
  widths=[6.4, 1.1, 2, 2, 2, 1.2, 2.3], size=7)
B("지수 11개 모두에서 같은 숫자를 썼다(파라미터를 지수마다 맞추지 않음). 원화 환산 후 값이고, 표의 값은 지수 11개의 중앙값이다.")
B("브레이크는 거의 모든 지수에서 3배의 원금 미달 확률을 낮췄지만(250일선 11/11), 나스닥100·S&P500·독일DAX를 빼면 여전히 27~80%였다. 1배 그냥 적립의 중앙값은 5%다.")
B("섞기 중에는 '250일선 + 신용 스프레드(BAA − 10년 국채)가 13주 동안 0.5%p 넘게 오르면 현금'과 '250일선 + 변동성 맞추기'가 꾸준히 나았다(원금 미달 중앙값 3배 27~34%, 2배 19~20%).")
B("3단 감속은 VIX 대신 그 지수의 변동성을 써도 결과가 거의 같았다.")

H("10. 한계")
B("나스닥100 실험은 환율을 무시했다. 원화로 보면 1997·2008년 환율 급등이 결과를 바꾼다(9장).")
B("합성 레버리지는 2010년 이후 실제와 맞췄지만, 1990년대 차입 가산금리(0.4% 가정)와 보수는 확인할 수 없다. 지수가 하루 −33% 넘게 빠지면 실제 3배 ETF는 청산된다(1990년 이후 나스닥100 하루 최대 낙폭은 2020-03-16 −12.2%).")
B("10년 구간 323개는 겹쳐 있어 독립 표본이 아니다. 실제로 독립인 10년은 3개 남짓이라 원금 미달 확률 몇 %p의 차이는 우연일 수 있다.")
B("다른 지수는 배당 제외 가격지수라 1배·레버리지 모두 실제보다 낮게 나온다. 레버리지는 배당도 L배로 받으므로 차이가 더 크다.")
B("세금은 매년 말 정산, 손실 이월 없음, 환차익 무시로 단순화했다.")

H("11. 결론")
P("① 레버리지 적립에 장기 이동평균선 브레이크를 걸면 꼬리 위험이 크게 준다. 나스닥100 1990~2026과 S&P500 1950~1999 두 곳에서 모두 확인됐다. "
  "VIX 단독·단기선·RSI는 효과가 없거나 해로웠다. 현금으로 빠졌던 돈을 재진입 때 모두 다시 넣어야 효과가 난다.")
P("② '250일선이면 원금 미달 5%'는 나스닥100 한 지수와 220~260일이라는 좁은 범위에서만 나온다. 다른 10개 지수(원화)에서는 브레이크를 걸어도 3배의 원금 미달 확률이 30~80%였다. "
  "3단 감속은 규칙이 복잡해진 만큼의 개선이 없었다.")
P("③ 실제로 쓴다면: 지수를 정하지 않은 레버리지 적립은 피하고, 하려면 장기선(200~250일 또는 10개월선) 하나에 신용 스프레드 같은 꼬리 신호를 더하는 단순한 규칙이 가장 꾸준했다.")
doc.core_properties.author = ""
doc.core_properties.last_modified_by = ""
doc.save(OUT)
print("저장:", OUT)
