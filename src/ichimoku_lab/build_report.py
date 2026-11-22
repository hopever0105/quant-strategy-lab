# -*- coding: utf-8 -*-
"""보고서 생성: results/ → 보고서_초안.docx (python build_report.py [최종])"""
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
OUT = HERE / ("일목균형표_검증_보고서.docx" if FINAL else "보고서_초안.docx")
NAVY = "1F3864"
rd = lambda f, **k: pd.read_csv(RES / f, **k)

SW, SW2, PRM, DS = rd("w_summary.csv"), rd("w_summary_cost2x.csv"), rd("w_params.csv"), rd("d_summary.csv")
VS = rd("w_vs_ma40.csv")
ROT = rd("rotation_summary.csv")
MLS, AUC, COEF = rd("ml_summary.csv"), rd("ml_auc.csv", index_col=0), rd("ml_logit_coef.csv", index_col=0)
BY = rd("w_by_index.csv")
Q5, FM, EXP, RB = rd("stk_quintile.csv"), rd("stk_fm.csv"), rd("stk_explain.csv"), rd("stk_robust.csv")
P2 = rd("stk_port2.csv")
P2R = rd("stk_port2_returns.csv", index_col=0, parse_dates=True)
RW = pd.read_pickle(RES / "_rets_w.pkl")


def pc(x, d=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def f2(x, d=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


# ------------------------------------------------------------ 차트
def ew(code, lo="1990-01-01"):
    df = pd.DataFrame({t: v[code] for t, v in RW.items() if code in v})
    df = df[df.index >= pd.Timestamp(lo)]
    return df.mean(axis=1).dropna()


fig, ax = plt.subplots(figsize=(10, 4))
for code, nm, col in [("BH", "보유(11개 지수 동일가중)", "#7f7f7f"), ("S01", "구름 위 보유", "#c55a11"),
                      ("S03", "기준선 위 보유", "#1f4e79"), ("Z1", "비교: 40주 이동평균 위", "#70ad47")]:
    e = (1 + ew(code)).cumprod()
    ax.plot(e.index, e.values, label=nm, color=col, lw=1.4)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.grid(alpha=.3)
ax.legend(fontsize=9)
ax.set_title("11개 지수 동일가중 누적 (1990~2026, 현지 통화, 배당 제외, 1990 = 1)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig1_index_equity.png", dpi=160)
plt.close(fig)

v = VS[(VS["시작"] == 2008)].set_index("전략")
codes = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S15", "S16", "S19", "S21", "S22", "S26", "Z1", "Z3"]
names = SW.set_index("전략")["전략명"].to_dict()
names.update({"Z1": "비교: 40주 이동평균 위", "Z3": "비교: 26주 이동평균 위"})
fig, ax = plt.subplots(figsize=(10, 5))
vals = [v.loc[c, "동일가중 샤프"] for c in codes]
cols = ["#70ad47" if c.startswith("Z") else "#1f4e79" for c in codes]
ax.barh(range(len(codes)), vals, color=cols)
ax.axvline(v.loc["BH", "동일가중 샤프"], color="k", ls="--", lw=1, label=f"보유 {v.loc['BH', '동일가중 샤프']:.2f}")
ax.set_yticks(range(len(codes)))
ax.set_yticklabels([names.get(c, c).replace("−", "-") for c in codes], fontsize=8)
ax.invert_yaxis()
ax.legend(fontsize=8)
ax.grid(alpha=.3, axis="x")
ax.set_title("2008~2026 동일가중 샤프 (11개 지수, 주봉)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig2_sharpe_2008.png", dpi=160)
plt.close(fig)

u = P2R["유니버스 동일가중"]
fig, ax = plt.subplots(figsize=(10, 3.8))
for col, nm, c in [("구름 신호 하위 20% 제외", "구름 신호 하위 20% 제외", "#1f4e79"),
                   ("둘 합(순위 평균) 하위 20% 제외", "구름 + 거래대금 신호 하위 20% 제외", "#70ad47"),
                   ("구름 신호 하위 20%", "구름 신호 하위 20%만(피할 종목)", "#c00000")]:
    e = ((1 + P2R[col]) / (1 + u)).cumprod()
    ax.plot(e.index, e.values, label=nm, color=c, lw=1.4)
ax.axhline(1, color="k", lw=.6)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.grid(alpha=.3)
ax.legend(fontsize=9)
ax.set_title("국내 종목: 유니버스 동일가중 대비 누적 상대 성과 (2000~2026, 비용 편도 0.3%)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig3_stock_relative.png", dpi=160)
plt.close(fig)

yr = ((1 + P2R["구름 신호 하위 20% 제외"]).groupby(P2R.index.year).prod() / (1 + u).groupby(u.index.year).prod() - 1)
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(yr.index, yr.values * 100, color=["#1f4e79" if x > 0 else "#c00000" for x in yr.values])
ax.axhline(0, color="k", lw=.6)
ax.grid(alpha=.3, axis="y")
ax.set_ylabel("%p")
ax.set_title("연도별 초과 수익: 구름 신호 하위 20% 제외 - 유니버스 동일가중", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig4_stock_yearly.png", dpi=160)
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


def IMG(f, w=16.5):
    doc.add_picture(str(RES / f), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


sw = SW.set_index("전략")
v90 = VS[VS["시작"] == 1990].set_index("전략")
v08 = VS[VS["시작"] == 2008].set_index("전략")
p2 = P2[P2["비용(편도)"] == 0.003].set_index("전략")
p2b = P2[P2["비용(편도)"] == 0.006].set_index("전략")
ex = EXP.set_index(["시작", "모형", "특징"])
cl = "구름 상단 이격"

t = doc.add_paragraph()
r = t.add_run("일목균형표는 이동평균보다 나은가")
r.bold = True
r.font.size = Pt(18)
r.font.color.rgb = RGBColor.from_string(NAVY)
P("11개 주가지수 타이밍 · 지수 돌려 담기 · 머신러닝 · 국내 전 종목(상장폐지 포함) 검증")

H("1. 요약")
B(f"지수 타이밍(11개 지수, 주봉): 일목 전략은 보유보다 최대 낙폭을 크게 줄였지만(구름 위 보유: 동일가중 {pc(v90.loc['BH', '최대낙폭'], 0)} → "
  f"{pc(v90.loc['S01', '최대낙폭'], 0)}), 1990년 이후 보유 대비 알파 t는 모두 2 미만이었다. "
  f"40주 이동평균선을 같이 넣으면 일목 전략의 알파 t가 {f2(v90.filter(regex='^S', axis=0)['알파t(보유+40주선 대비)'].min())}~"
  f"{f2(v90.filter(regex='^S', axis=0)['알파t(보유+40주선 대비)'].max())}(1990년 이후)로, 이동평균선 이상의 정보가 없었다.")
B(f"가장 기본인 '구름 위 보유'는 2008년 이후 샤프 {f2(v08.loc['S01', '동일가중 샤프'])}로 보유({f2(v08.loc['BH', '동일가중 샤프'])})보다 낮았다. "
  f"오래 버틴 것은 기준선(26주 중간값) 위 보유({f2(v08.loc['S03', '동일가중 샤프'])})와 전환선 > 기준선({f2(v08.loc['S04', '동일가중 샤프'])})인데, "
  f"40주선({f2(v08.loc['Z1', '동일가중 샤프'])})과 비슷했다.")
B(f"거래량(OBV 구름, 거래량 가중 일목, 돌파 주 거래량)과 거시 필터(VIX, 장단기 금리 역전, 신용 스프레드, 금융여건지수, 삼의 법칙, 달러)를 얹으면 "
  f"신용 스프레드 필터(1990년 이후 샤프 {f2(v90.loc['S21', '동일가중 샤프'])})처럼 구름 위 보유({f2(v90.loc['S01', '동일가중 샤프'])})보다 나아진 것은 있었지만, "
  f"40주선({f2(v90.loc['Z1', '동일가중 샤프'])})을 넘은 것은 없었다.")
B(f"지수 돌려 담기(원화 기준): 일목 기준 상위 3개는 샤프 {f2(ROT.set_index('전략').iloc[0]['샤프'])}로 11개 동일가중 보유"
  f"({f2(ROT.set_index('전략').loc['보유: 11개 지수 동일가중', '샤프'])})보다 낮았고, 같은 방식의 26주 수익 상위 3개(40주선 필터)가 "
  f"{f2(ROT.set_index('전략').loc['R4 비교: 40주선 위 + 26주 수익 상위 3', '샤프'])}로 가장 나았다.")
B(f"머신러닝(일목·거래량·거시 특징 20개, 연 단위 표본 밖): 다음 4주 방향 AUC 로지스틱 {AUC.iloc[0, 0]:.3f}, 부스팅 {AUC.iloc[1, 0]:.3f}으로 예측력이 없었다.")
B(f"국내 종목에서는 하나가 살아남았다: '구름 상단이 40주 이동평균보다 높은 종목'(26~78주 전 가격 범위의 중간값이 최근 평균보다 높은, 즉 예전 고점 아래에 갇힌 종목)이 "
  f"다음 4주에 뒤처진다. 모멘텀·52주 고점·급등·변동성·거래대금을 모두 통제해도 t {f2(ex.loc[('2000', '+ 네 요인 + 거래대금 비율', cl), 't'] if ('2000', '+ 네 요인 + 거래대금 비율', cl) in ex.index else ex.loc[(2000, '+ 네 요인 + 거래대금 비율', cl), 't'])}"
  f"(2013년 이후 {f2(ex.loc[(2013, '+ 네 요인 + 거래대금 비율', cl), 't'])}). 이 신호의 하위 20%를 빼는 필터가 비용 후 연 "
  f"{pc(p2.loc['구름 신호 하위 20% 제외', '동일가중 대비 연 초과'])} 초과(t {f2(p2.loc['구름 신호 하위 20% 제외', '초과 t'])}, "
  f"{p2.loc['구름 신호 하위 20% 제외', '동일가중 이긴 해']}년), 비용 2배에도 t {f2(p2b.loc['구름 신호 하위 20% 제외', '초과 t'])}.")
P("결론: 지수를 사고팔 때 일목균형표는 40주 이동평균선의 다른 모양일 뿐이다. 쓸모가 있는 곳은 종목 단위의 '피할 종목' 필터였다.", bold=True)

H("2. 일목균형표와 전략 규칙")
P("일목균형표는 '기간 중간값' 다섯 개로 이뤄진다. 최근 9주 최고가 110·최저가 90이면 전환선 = (110 + 90) ÷ 2 = 100이다.")
T(["선", "계산 (주봉 기본 9·26·52)", "이 실험에서 쓰는 방법"], [
    ["전환선", "(최근 9봉 최고 + 최저) ÷ 2", "기준선과 교차, 종가 대비 이격"],
    ["기준선", "(최근 26봉 최고 + 최저) ÷ 2", "종가 > 기준선이면 보유, 이격 = 종가 ÷ 기준선 − 1"],
    ["선행스팬1", "(전환선 + 기준선) ÷ 2, 26봉 앞에 그림", "오늘 보이는 구름 = 26봉 전에 계산된 값(미래정보 아님)"],
    ["선행스팬2", "(최근 52봉 최고 + 최저) ÷ 2, 26봉 앞에 그림", "구름 상단 = 두 선행스팬 중 큰 값"],
    ["후행스팬", "종가를 26봉 뒤로 그림", "= 오늘 종가 > 26봉 전 종가 (26주 모멘텀과 같음)"],
], widths=[2.3, 6, 8.2])
P("지수 전략은 그 주 금요일 종가로 정하고 다음 주 수익에 적용했다. 비중이 바뀌면 편도 0.1%를 뺐다. 현금 구간에는 그 나라 3개월 금리를 받는다.")
rows = []
for c in ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13", "S14", "S15", "S16", "S17", "S18",
          "S19", "S20", "S21", "S22", "S23", "S24", "S25", "S26", "S27"]:
    rows.append([c, sw.loc[c, "분류"], sw.loc[c, "전략명"]])
rows += [["Z1", "비교(일목 아님)", "40주(약 200일) 이동평균 위 보유"], ["Z2", "비교(일목 아님)", "12개월 수익 > 0"],
         ["Z3", "비교(일목 아님)", "26주 이동평균 위 보유"]]
T(["코드", "분류", "규칙"], rows, widths=[1.3, 3.2, 12])

H("3. 데이터")
T(["항목", "출처·기간", "처리"], [
    ["지수 11개", "야후 일봉 OHLCV: S&P500(1927~), 나스닥100(1985~), 다우(1992~), 러셀2000(1987~), 코스피(1996~), 코스닥(2000~), "
     "닛케이225(1965~), 항셍(1986~), 상해종합(1997~), 영국 FTSE(1984~), 독일 DAX(1987~)", "배당 제외 가격지수. 주봉은 금요일 마감"],
    ["환율", "FRED 연준 환율(원·엔·홍콩달러·위안·파운드 1971~1981~, 유로 1999~, 그 전은 마르크 월평균)", "돌려 담기의 원화 환산"],
    ["현금 금리", "미국 13주 국채, 각국 3개월 금리(FRED, 월)", "월 자료는 다음 달 첫날부터 사용. 자료 없는 앞 구간은 미국 금리"],
    ["거시", "VIX, 장단기 금리차(10년−3개월), BAA 스프레드, 시카고 연은 금융여건지수, 삼의 법칙, 달러인덱스", "발표 시차: 일별 1일, 금융여건지수 6일, 삼의 법칙 1개월+5일"],
    ["국내 종목", "stock_db 일봉 1999~2026(상장폐지 포함), quant/ohlc_panel.py load()", "가격 단절·단독 급등 보정 후 검사 통과. 거래량 대신 거래대금"],
], widths=[2.3, 9, 5.2])
P("데이터 검사: 지수 하루 ±15% 초과는 8건(S&P500 1933·1987, 나스닥100 1987·2001-01-03, 항셍 1987·1989·1997, 코스피 2026-07-31 +17.9%)이고, "
  "코스피 건은 KRX 공식 지수(등락률 +17.91%)와 같아 실제 값으로 두었다.")

H("4. 결과 ① 지수 타이밍 (11개 지수, 주봉 9·26·52)")
IMG("fig1_index_equity.png")
rows = []
for c in ["BH", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S12", "S14", "S15", "S16", "S17", "S19", "S20", "S21", "S22",
          "S23", "S24", "S26", "S27", "Z1", "Z2", "Z3"]:
    a, b = v90.loc[c], v08.loc[c]
    s = sw.loc[c] if c in sw.index else None
    rows.append([names.get(c, "보유") if c != "BH" else "보유", f2(a["동일가중 샤프"]), pc(a["최대낙폭"], 0), f2(b["동일가중 샤프"]),
                 f2(a["알파t(보유 대비)"]) if c != "BH" else "-", f2(a["알파t(보유+40주선 대비)"]) if c not in ("BH", "Z1") else "-",
                 s["보유보다 샤프 높은 지수"] if s is not None else "-", f2(s["매매(연) 중앙값"], 1) if s is not None else "-"])
T(["전략", "샤프 1990~", "최대 낙폭 1990~", "샤프 2008~", "알파 t (보유 대비)", "알파 t (보유+40주선 대비)", "보유보다 샤프 높은 지수", "매매(연)"],
  rows, widths=[5.4, 1.4, 1.6, 1.4, 1.6, 1.9, 1.7, 1.2], size=7)
P("읽는 법: '동일가중'은 11개 지수에 같은 전략을 각각 쓰고 수익을 같은 비중으로 합친 것(그 시점에 데이터가 있는 지수만)이다. "
  "알파 t(보유+40주선 대비)가 0 근처면 그 전략의 성과는 보유와 40주선을 섞은 것으로 다 설명된다는 뜻이다.")
IMG("fig2_sharpe_2008.png", 15)
B("1929년부터 보면 거의 모든 일목 전략의 알파 t가 2~3대지만, 이는 대공황을 피한 S&P500 한 개 지수의 효과다. 지수 대부분이 있는 1990년 이후에는 2를 넘는 전략이 없다.")
B("역추세(이격이 크게 벌어지면 매수) 두 개는 11개 지수 중 0~2개에서만 보유를 이겼다. 지수에서는 '많이 빠졌으니 산다'가 통하지 않았다.")
B("구름 돌파 주 거래량 확인(S14)은 진입이 너무 드물어 투자 비중이 7%에 그쳤다.")
BK = rd("buckets.csv")
H("구름에서 몇 % 떨어져 있느냐에 따라", 2)
labs = ["−15% 아래", "−15~−10%", "−10~−5%", "−5~0%", "구름 안 / 선 위 0", "0~+5%", "+5~+10%", "+10~+15%", "+15~+20%", "+20% 위"]
rows = []
for k in labs:
    a = BK[(BK["기간"] == "1990~2007") & (BK["기준"] == "구름") & (BK["거리"] == k)]
    b = BK[(BK["기간"] == "2008~2026") & (BK["기준"] == "구름") & (BK["거리"] == k)]
    c40 = BK[(BK["기간"] == "2008~2026") & (BK["기준"] == "40주선") & (BK["거리"] == k)]
    rows.append([k.replace("구름 안 / 선 위 0", "구름 안"), pc(a["다음 4주 초과(평균)"].iloc[0], 2), pc(b["다음 4주 초과(평균)"].iloc[0], 2),
                 pc(c40["다음 4주 초과(평균)"].iloc[0], 2) if len(c40) else "-"])
T(["종가와 구름의 거리 (구름 위면 상단, 아래면 하단 기준)", "다음 4주 초과 1990~2007", "다음 4주 초과 2008~2026", "참고: 40주선 기준 2008~2026"], rows,
  widths=[6.5, 3.3, 3.3, 3.4])
B("2007년까지는 교과서대로 구름 위 +5~10%가 가장 좋았고(4주 +0.94%), 구름 아래는 거의 0이었다. 구름 위라도 +20%를 넘으면 낮아졌다.")
B("2008년 이후는 구름 한참 아래(−15%)가 가장 좋았다(+1.21%). 2009·2020·2022년처럼 급락 뒤 반등이 빨라졌기 때문이다. 구름 위는 거리와 관계없이 비슷했다. "
  "40주선 기준으로 나눠도 모양이 같다. 11개 지수의 같은 주를 따로 셌으므로 구간 사이 비교용으로만 본다.")

H("5. 결과 ② 지수 돌려 담기 (원화 기준, 1991~2026)")
rows = [[r["전략"], pc(r["연수익률"]), pc(r["변동성"]), f2(r["샤프"]), pc(r["최대낙폭"], 0),
         f2(r.get("회전율(연)", np.nan), 1)] for _, r in ROT.iterrows()]
T(["전략", "연수익률", "변동성", "샤프", "최대 낙폭", "회전율(연)"], rows, widths=[7, 1.8, 1.8, 1.5, 1.8, 1.8])
P("매주 원화로 환산한 11개 지수 중에서 고른다. 빈자리는 한국 3개월 금리를 받는다. 일목 기준 고르기는 모두 동일가중 보유보다 못했다. "
  "같은 방식으로 26주 수익 상위를 고르면 더 나았다. 고르는 기준에서도 일목보다 단순 모멘텀이 나았다.")

H("6. 결과 ③ 머신러닝")
P(f"특징 20개(일목 이격 8, 4주 수익·13주 변동성·40주선 이격, 거래량 비율·OBV 구름 위치, 거시 7)로 다음 4주에 현금을 이길지 맞혔다. "
  f"11개 지수를 합쳐 매년 1월에 그 전 자료로 다시 학습했고, 정답이 확정 안 된 마지막 4주는 학습에서 뺐다. 2000~2026 표본 밖 결과다.")
rows = [[r["전략"], f2(r["동일가중 샤프"]), pc(r["동일가중 최대낙폭"], 0), f2(r["알파t(보유 대비)"]) if r["전략"] != "보유" else "-",
         f2(r["알파t(보유+40주선 대비)"]) if r["전략"] not in ("보유", "Z1 40주선") else "-"] for _, r in MLS.iterrows()]
T(["전략", "동일가중 샤프", "최대 낙폭", "알파 t (보유 대비)", "알파 t (보유+40주선)"], rows, widths=[5, 2.5, 2.5, 3, 3])
P(f"표본 밖 AUC 로지스틱 {AUC.iloc[0, 0]:.3f}, 부스팅 {AUC.iloc[1, 0]:.3f}. 계수가 큰 특징은 기준선 이격(+)과 구름 하단 이격(−)이었지만, "
  "합쳐서 다음 4주 방향을 맞히지는 못했다. 40주선 하나가 모델 두 개보다 나았다.")

H("7. 결과 ④ 국내 종목 (상장폐지 포함, 2000~2026)")
P("유니버스는 주간 거래대금 52주 평균(최근 4주 제외)이 50억 원 이상인 종목이다. 처음에 쓴 '최근 4주 평균' 기준은 거래가 갑자기 몰린 종목을 끌어들였고, "
  "그런 종목이 이후 부진해 유니버스 동일가중이 연 −5%로 왜곡됐다. 그래서 바꿨다. 4주마다 겹치지 않게 순위를 매겨 다음 4주 수익을 봤다. "
  "특징은 날짜마다 0~1 순위로 바꿔 Fama-MacBeth 회귀를 했다. 가격 수준(수정주가)은 특징에 쓰지 않았다.")
rows = []
for _, r in Q5.iterrows():
    rows.append([r["특징"], pc(r["상위-하위 4주 평균"], 2), f2(r["t"]), pc(r["2000~2012 평균"], 2), pc(r["2013~ 평균"], 2)])
T(["특징 (거래대금 5억 이상 유니버스, 단독)", "상위−하위 4주", "t", "2000~2012", "2013~"], rows, widths=[6.5, 2.5, 1.5, 2.5, 2.5])
P("단독으로 보면 구름 상단·하단 이격만 의미가 있었다. 40주선 이격을 같이 넣으면 구름 상단 이격의 t가 커지고, 40주선 이격의 부호가 반대로 바뀐다. "
  "두 값의 비율, 즉 '구름 상단이 40주 평균보다 얼마나 높은가'가 실제 신호라는 뜻이다.")
rows = []
for lo in (2000, 2013):
    for m in ["40주선 + 구름 상단", "+ 12-1 모멘텀", "+ 52주 고점 근접", "+ 최대 주간 상승", "+ 26주 변동성", "+ 네 요인 전부", "+ 네 요인 + 거래대금 비율"]:
        if (lo, m, cl) in ex.index:
            rows.append([f"{lo}~", m, f2(ex.loc[(lo, m, cl), "계수"] * 100, 2) + "%p", f2(ex.loc[(lo, m, cl), "t"])])
T(["기간", "통제한 요인", "구름 상단 이격 계수(4주)", "t"], rows, widths=[1.5, 6, 4, 2])
B("통제 요인: 12-1 모멘텀(4주 전 ÷ 52주 전 − 1), 52주 고점 근접, 최대 주간 상승(복권형 급등), 26주 변동성, 거래대금 비율(최근 ÷ 52주 평균). "
  "모두 넣어도 t가 2000년 이후 3.5, 2013년 이후 2.5다. 특징 10개를 시험했으므로 여러 번 시험한 것을 보정한 기준(약 2.8)으로 보면 전체 기간은 넘고 2013년 이후는 경계선이다.")
B("거래대금 비율(거래가 갑자기 몰린 종목은 다음 4주에 진다)이 t −9.9로 더 강했지만, 신호 장부 1번 '회전율'과 같은 정보라 새 신호가 아니다.")
r_ = RB[(RB["보유(주)"] == 4) & (RB["모형"] == "40주선 + 구름 상단 (1년 전 값)") & (RB["특징"] == cl)]
B("1년 전 값으로 바꾸면 소형 포함 유니버스에서는 t 1.4로 약해지고, 대형(주간 200억 이상)에서는 남는다. 시점 신호와 종목 성격이 섞여 있다.")
IMG("fig3_stock_relative.png")
rows = []
for k in ["유니버스 동일가중", "구름 신호 상위 20%", "구름 신호 하위 20%", "구름 신호 하위 20% 제외", "거래대금 신호 하위 20% 제외",
          "둘 합(순위 평균) 상위 20%", "둘 합(순위 평균) 하위 20% 제외"]:
    a, b = p2.loc[k], p2b.loc[k]
    rows.append([k.replace("거래대금 신호", "거래대금 신호(낮을수록 좋음)").replace("둘 합(순위 평균)", "구름 + 거래대금"),
                 pc(a["연수익률"]), f2(a["샤프(현금 0)"]), pc(a["최대낙폭"], 0), pc(a["동일가중 대비 연 초과"]) if k != "유니버스 동일가중" else "-",
                 f2(a["초과 t"]), a["동일가중 이긴 해"] if k != "유니버스 동일가중" else "-", pc(a["2013~ 연 초과"]) if k != "유니버스 동일가중" else "-",
                 f2(b["초과 t"])])
T(["포트폴리오 (4주 리밸런싱, 동일가중)", "연수익률", "샤프", "최대 낙폭", "연 초과", "초과 t", "이긴 해", "2013~ 연 초과", "비용 2배 t"],
  rows, widths=[5.2, 1.5, 1.2, 1.5, 1.5, 1.3, 1.4, 1.7, 1.5], size=7)
P("'구름 신호'는 40주 평균 ÷ 구름 상단이 높을수록(구름이 최근 평균 아래에 있을수록) 좋은 순서다. 하위 20%만 담으면 연 −14.7%로 크게 진다. "
  "공매도가 어려운 개인에게는 이 20%를 빼는 '제외 필터'가 실제로 쓸 수 있는 형태이고, 27년 중 25년 이겼다.")
IMG("fig4_stock_yearly.png")

H("8. 강건성 검증")
s2 = SW2.set_index("전략")
T(["확인", "결과"], [
    ["거래비용 2배(편도 0.2%)", f"지수 타이밍 순위 그대로: 기준선 위 보유 동일가중 샤프 {f2(sw.loc['S03', '동일가중 샤프'])} → {f2(s2.loc['S03', '동일가중 샤프'])}, 구름 위 보유 {f2(sw.loc['S01', '동일가중 샤프'])} → {f2(s2.loc['S01', '동일가중 샤프'])}"],
    ["파라미터 (5·13·26 / 7·22·44 / 12·33·66 / 18·52·104)", "짧은 설정일수록 구름 위 보유가 나아지고(5·13·26에서 2008년 이후 샤프 0.40), 18·52·104는 나빠짐. 어느 설정에서도 40주선 대비 우위는 없음"],
    ["일봉 9·26·52일 / 45·130·260일", "일봉 9·26·52일 구름은 1990년 이전 덕에 전체 샤프가 높지만 2008년 이후 0.29~0.39로 보유(0.44)보다 낮고, 매매가 연 6~12회"],
    ["무작위 이동 비교", "같은 투자 비중·매매 횟수를 유지한 채 포지션을 시간 이동(300회): 기준선 위 보유·후행스팬·일목 점수만 지수 중앙값 90% 이상, 구름 위 보유는 76%"],
    ["기간 분할", "지수: 일목 우위는 대부분 2007년 이전. 종목 제외 필터: 전체 연 +3.0% 대비 2013년 이후 연 +1.3%로 절반 이하"],
    ["유동성", "종목 신호는 주간 거래대금 5억·50억·200억 이상 모두 t 5 이상(40주선 통제)"],
    ["보유 기간", "종목 신호 1주 t 6.8, 4주 5.3, 13주 3.5 (40주선 통제)"],
], widths=[5, 11.5])

H("9. 한계")
B("지수는 배당 제외 가격지수다. 보유와 전략 모두 같은 조건이지만, 현금 구간에 금리를 받는 전략 쪽이 배당만큼 유리하게 나온다(투자 비중이 낮을수록 더).")
B("1990년 이전 비교는 S&P500·닛케이 등 일부 지수뿐이다. 영국·독일·중국 3개월 금리가 없는 앞 구간은 미국 금리로 대체했다.")
B("국내 유니버스는 시가총액이 아니라 거래대금으로 골랐다. 거래대금 기준이 결과를 크게 바꿀 수 있음을 7장에서 확인했다(최근 4주 기준이면 동일가중 연 −5%).")
B("종목 신호는 10개 특징 중 고른 것이라 2013년 이후 t 2.5는 여러 번 시험한 것을 보정하면 경계선이다. 다음 확인은 2027년 이후 자료로 하는 포워드 검증이다.")
B("거래비용은 편도 0.3%로 단순화했다. 소형주 호가 차이와 시장 충격은 반영하지 않았다.")

H("10. 결론")
P("① 지수 사고팔기: 일목균형표의 구름·기준선·후행스팬은 모두 '최근 6개월~1년 가격이 위인가 아래인가'를 다르게 잰 것이다. 40주 이동평균선을 넣으면 남는 정보가 없다. "
  "거래량과 거시 지표를 얹거나 머신러닝으로 합쳐도 마찬가지였다.")
P("② 종목 고르기: '구름 상단이 40주 평균보다 높은 종목', 즉 1~1.5년 전 고점대 아래에서 회복하지 못한 종목은 다음 4주에 진다. "
  "알려진 요인을 통제해도 남았고, 하위 20%를 빼는 필터가 비용 2배에서도 유지됐다. 다만 2013년 이후 크기가 절반 이하로 줄어 포워드 검증 대상으로 둔다.")
doc.core_properties.author = ""
doc.core_properties.last_modified_by = ""
doc.save(OUT)
print("저장:", OUT)
