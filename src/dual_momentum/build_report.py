# -*- coding: utf-8 -*-
"""보고서 생성: results/ → 보고서_초안.docx (python build_report.py 최종 → 듀얼모멘텀_검증_보고서.docx)"""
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

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CH = HERE / "charts"
FINAL = len(sys.argv) > 1 and sys.argv[1] == "최종"
OUT = HERE / ("듀얼모멘텀_검증_보고서.docx" if FINAL else "보고서_초안.docx")
NAVY = "1F3864"


def rd(f, **k):
    return pd.read_csv(RES / f, **k)


def pc(x, d=1):
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def f2(x, d=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


S1 = rd("1_요약.csv")
S1B = rd("1b_거래대금유니버스.csv")
F1 = {m: rd(f"1_팩터_{m}.csv") for m in ["KR", "US"]}
DEC = {m: rd(f"2_10분위_{m}.csv", index_col=0) for m in ["KR", "US"]}
CR = {m: rd(f"2_크래시_{m}.csv") for m in ["KR", "US"]}
BL = {m: rd(f"2_블록_{m}.csv") for m in ["KR", "US"]}
G = {m: rd(f"2_격자_{m}.csv") for m in ["KR", "US"]}
SC = {m: rd(f"3_점수비교_{m}.csv") for m in ["KR", "US"]}
SCD = {m: rd(f"3_점수_10분위_{m}.csv", index_col=0) for m in ["KR", "US"]}
SCC = {m: rd(f"3_점수_크래시_{m}.csv") for m in ["KR", "US"]}
Q1 = {m: rd(f"4_Q1_모멘텀인가저변동인가_{m}.csv") for m in ["KR", "US"]}
Q2 = {m: rd(f"4_Q2_무작위대조_{m}.csv") for m in ["KR", "US"]}
Q3 = {m: rd(f"4_Q3_비용_{m}.csv") for m in ["KR", "US"]}
Q4 = {m: rd(f"4_Q4_제외기준_{m}.csv") for m in ["KR", "US"]}
Q5 = {m: rd(f"4_Q5_52주고점결합_{m}.csv") for m in ["KR", "US"]}
YR = {m: rd(f"4_연도별_{m}.csv", index_col=0) for m in ["KR", "US"]}
MK = {"KR": "한국", "US": "미국"}
BN = {"KR": "코스피", "US": "SPY"}

# ------------------------------------------------------------ 차트: 10분위
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, m in zip(axs, ["KR", "US"]):
    d = DEC[m].iloc[:10]
    ew = DEC[m].loc["전체 동일가중", "연환산(단순×12)"]
    v = (d["연환산(단순×12)"] - ew) * 100
    ax.bar(range(1, 11), v.values, color=["#c00000" if x < 0 else "#1f4e79" for x in v.values])
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("12-1 모멘텀 분위 (1 = 가장 낮음, 10 = 가장 높음)")
    ax.set_ylabel("동일가중 대비 연 %p")
    ax.set_title(f"{MK[m]}: 분위별 다음 달 수익 − 동일가중 (비용 전)", fontsize=10)
    ax.grid(alpha=.3, axis="y")
fig.tight_layout()
fig.savefig(CH / "r_10분위.png", dpi=160)
plt.close(fig)

# 차트: 점수별 10분위 (한국)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, m in zip(axs, ["KR", "US"]):
    d = SCD[m] * 100
    for nm, row in d.iterrows():
        ax.plot(range(1, 11), row.values, marker="o", ms=3, lw=1.8 if nm.startswith("S4") else 1.0, label=nm)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(1, 11))
    ax.set_title(f"{MK[m]}: 점수별 분위 수익 − 동일가중 (연 %p, 비용 전)", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CH / "r_점수별분위.png", dpi=160)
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
        e = doc.paragraphs[-1]._element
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
    doc.add_picture(str(f), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def q(df, **kw):
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    return x.iloc[0]


# 숫자 꺼내기
fin = {}
for m in ["KR", "US"]:
    a = q(Q1[m], 전략="S4 듀얼(D) vs 전체 동일가중", 구간="전체")
    b = q(Q1[m], 전략="S4 듀얼(D) vs 전체 동일가중", 구간="뒤(2013~)")
    mm = q(Q1[m], 전략="S4 듀얼(D) vs 저변동 동일가중+같은 시장 필터", 구간="전체")
    mb = q(Q1[m], 전략="S4 듀얼(D) vs 저변동 동일가중+같은 시장 필터", 구간="뒤(2013~)")
    lv = q(Q1[m], 전략="저변동 동일가중 vs 전체 동일가중", 구간="전체")
    base = S1[(S1["시장"] == MK[m])].set_index("전략")
    fin[m] = dict(a=a, b=b, mm=mm, mb=mb, lv=lv, base=base)

title = "듀얼 모멘텀 검증 보고서 (한국·미국)" + ("" if FINAL else " — 초안")
p = doc.add_paragraph()
r = p.add_run(title)
r.bold = True
r.font.size = Pt(18)
r.font.color.rgb = RGBColor.from_string(NAVY)
P("12-1개월 종목 모멘텀(상대) + 절대 모멘텀 필터를 한국·미국 주식에 적용하고, 보완 질문을 세 번 던져 고친 결과입니다. 포트폴리오용 검증이며 실제 매매 코드는 없습니다.")

# ------------------------------------------------------------ 1. 요약
H("1. 요약")
k, u = fin["KR"], fin["US"]
B(f"원래 듀얼 모멘텀(12-1개월 상위 10%, 시장·종목 절대 필터)은 두 시장 모두 같은 유니버스 동일가중을 이기지 못했다. "
  f"한국 연 {pc(k['base'].loc['D 듀얼(종목+시장)', '연수익(CAGR)'])}(동일가중 {pc(k['base'].loc['유니버스 동일가중', '연수익(CAGR)'])}), "
  f"미국 연 {pc(u['base'].loc['D 듀얼(종목+시장)', '연수익(CAGR)'])}(동일가중 {pc(u['base'].loc['유니버스 동일가중', '연수익(CAGR)'])}).")
B("이유(보완 1회차): 한국은 모멘텀 맨 위 10분위가 오히려 나빴고(6~9분위만 좋음), 미국은 약세장 뒤 반등하는 달에 크게 깨졌다(모멘텀 크래시).")
B("보완 2회차: 문헌에 있는 고침 5가지를 앞 절반(2000~2012)으로 고르는 규칙을 먼저 정하고 비교 → 두 시장 모두 "
  "'60일 변동성 상위 20%를 먼저 빼고 12-1 모멘텀 상위 20%'(이하 S4)가 뽑혔다.")
B(f"S4 듀얼(비용 후): 한국 연 {pc(k['a']['연수익(CAGR)'])}·샤프 {f2(k['a']['샤프'])}·최대낙폭 {pc(k['a']['최대낙폭'], 0)} "
  f"(전체 동일가중 대비 알파 연 {pc(k['a']['알파(연)'])}, t {f2(k['a']['알파 t'])}), "
  f"미국 연 {pc(u['a']['연수익(CAGR)'])}·샤프 {f2(u['a']['샤프'])}·최대낙폭 {pc(u['a']['최대낙폭'], 0)} (알파 연 {pc(u['a']['알파(연)'])}, t {f2(u['a']['알파 t'])}).")
B(f"보완 3회차: 좋아진 몫의 대부분은 '변동성 큰 종목 빼기'에서 나왔다(저변동 동일가중만으로 한국 알파 t {f2(k['lv']['알파 t'])}, 미국 {f2(u['lv']['알파 t'])}). "
  f"모멘텀이 그 위에 더한 몫은 한국 연 {pc(k['mm']['알파(연)'])}(t {f2(k['mm']['알파 t'])}), 미국 연 {pc(u['mm']['알파(연)'])}(t {f2(u['mm']['알파 t'])})이고, "
  f"뒤 절반(2013~)에서는 t {f2(k['mb']['알파 t'])}·{f2(u['mb']['알파 t'])}로 약해졌다.")
B("판정: '고변동 제외 + 모멘텀'은 방향이 두 시장·두 구간에서 같지만 표본 밖 유의성은 약하다 → 신호 장부 2(보조)로 둔다. 원래 12-1 듀얼 모멘텀은 효과 없음.")

# ------------------------------------------------------------ 2. 규칙
H("2. 전략 규칙")
T(["항목", "한국", "미국"], [
    ["유니버스", "월말 시가총액 상위 500 (우선주·스팩 제외, 60일 평균 거래대금 1억 원 이상, 252거래일 이상 상장, 상장폐지 종목 포함)",
     "월말 60일 평균 거래대금 상위 1,000 (주가 $5 이상, ETF 제외, 252거래일 이상)"],
    ["기간", "2000-01 ~ 2026-10 (월말 리밸런싱 321회)", "2000-01 ~ 2026-11 (322회)"],
    ["상대 모멘텀", "12-1 모멘텀 = 21거래일 전 가격 ÷ 252거래일 전 가격 − 1, 상위 10%(기본) / 20%(보완)", "같음"],
    ["절대 모멘텀(종목)", "그 종목 12-1 모멘텀 > 같은 기간 무위험 누적 수익, 못 넘으면 그 자리 현금", "같음"],
    ["절대 모멘텀(시장)", "코스피 12개월 수익 > 무위험 12개월 → 아니면 전부 현금", "SPY 12개월 수익 > 3개월 국채 12개월"],
    ["비중·보유", "동일가중, 다음 월말까지 보유(기간 중 비중은 가격 따라 흘러감)", "같음"],
    ["현금", "한국 3개월 금리(FRED)", "미국 3개월 국채(FRED DTB3)"],
    ["거래비용", "편도 0.25%(왕복 0.5%), 2·3배도 시험", "편도 0.10%(왕복 0.2%), 2·3배도 시험"],
    ["벤치마크", "코스피(가격지수), 같은 유니버스 동일가중", "SPY(배당 포함), 같은 유니버스 동일가중"],
    ["평가", "CAGR·변동성·샤프·최대낙폭·회전율·거래 수·연도별, 월간 알파(Newey-West t, 시차 3), 10분위 상위−하위·순위 IC", "같음"],
], widths=[3, 7, 7])
P("A~D 네 가지를 함께 돌렸다: A 상대만, B 상대+종목 절대, C 상대+시장 절대, D 상대+종목+시장(듀얼). 상위 10% 안에서는 종목 절대 필터가 거의 걸리지 않아 B≈A, D≈C였다.")

# ------------------------------------------------------------ 3. 데이터
H("3. 데이터와 검사")
B("한국 일봉: quant/ohlc_panel.py 의 load()(1999-01~2026-10-22, 상장폐지 포함 4,625종목). 액면분할·감자 단절 4,083건, 상장폐지 보강 구간 단독 급등 5건 보정 후 검사 통과.")
B("한국 시가총액: MySQL 의 krx_stock_daily(2010~) > kor_ohlcv_raw(1999~2018) > kor_price_delisted(상장폐지) 순으로 월말 값만 사용(KRX 새 요청 없음).")
B("미국 일봉: MySQL us_price 수정종가(1997~, ETF 제외). 하루 ±80% 이상 수익 5,419건은 데이터 오류로 보고 0 처리.")
ck = rd("0_데이터검사.csv")
T(["시장", "항목", "값"], [[r["시장"], r["항목"], r["값"]] for _, r in ck.iterrows()], widths=[2, 11, 3])
P("극단일 검사: 한국 D 전략의 하루 최대 +20.3%(2026-07-31), 최저 −16.1%(2026-03-04)는 같은 날 코스피 +17.9%·−12.1%와 함께 움직였고, KRX 지수 자료(krx_index_daily)로 실제 지수 움직임임을 확인했다. "
  "한 종목 기여는 최대 0.6%p(가격제한 30% × 비중 2%)로 단일 종목 오류가 아니다. 변동성은 한국 D 전략이 코스피의 1.02배, 미국 1.38배.")
P("유니버스를 바꾼 이유: 처음엔 한국도 거래대금 상위 500으로 골랐으나 그 유니버스 동일가중이 연 "
  f"{pc(q(S1B[S1B['시장'] == '한국'], 전략='유니버스 동일가중')['연수익(CAGR)'])}(코스피 +7.0%)였다. 같은 패널에서 전 종목 동일가중은 연 +10.4%라 데이터 오류가 아니라 "
  "'최근 거래가 몰린 종목은 다음 달에 약하다'(신호 장부 1번 회전율과 같은 현상)는 효과다. 모멘텀 효과와 섞이지 않도록 시가총액 기준으로 바꿨다.")
B("생존편향: 한국은 상장폐지 종목 포함(폐지 후 수익 0, 정리매매 하락 반영). 미국 us_price 는 현재 종목 위주라 생존편향이 있어 미국 숫자는 '방향 확인'용이다.")
B("미래정보: 신호는 모두 리밸런싱일 종가까지의 가격·거래대금·시가총액만 쓴다. 수정주가 가격 수준, 업종 같은 생존 여부를 알려주는 정보는 쓰지 않았다.")

# ------------------------------------------------------------ 4. 기본 결과
H("4. 기본 결과 (원래 듀얼 모멘텀, 상위 10%)")
for m in ["KR", "US"]:
    P(f"{MK[m]} (비용 후, 알파는 {BN[m]} 대비)", bold=True)
    b = fin[m]["base"]
    rows = []
    for nm in ["A 상대 모멘텀", "B 듀얼(종목 절대)", "C 듀얼(시장 절대)", "D 듀얼(종목+시장)", "유니버스 동일가중", BN[m]]:
        x = b.loc[nm]
        rows.append([nm, pc(x["연수익(CAGR)"]), pc(x["변동성"]), f2(x["샤프"]), pc(x["최대낙폭"], 0),
                     pc(x.get("알파(연)", np.nan)), f2(x.get("알파 t", np.nan)), x.get("이긴 해", "-") if isinstance(x.get("이긴 해"), str) else "-",
                     f2(x.get("연 회전율(편도)", np.nan), 1), "-" if not np.isfinite(x.get("거래 수", np.nan)) else f"{int(x['거래 수']):,}"])
    T(["전략", "연수익", "변동성", "샤프", "최대낙폭", "알파(연)", "알파 t", "이긴 해", "연 회전율", "거래 수"], rows,
      widths=[3.6, 1.4, 1.4, 1.1, 1.4, 1.4, 1.1, 1.3, 1.3, 1.4])
f1k, f1u = F1["KR"].set_index("구간"), F1["US"].set_index("구간")
P(f"롱숏 팩터(10분위 상위−하위, 비용 전): 한국 월 {pc(f1k.loc['전체', '상위하위_월평균'], 2)}(t {f2(f1k.loc['전체', '상위하위_t'])}), 순위 IC t {f2(f1k.loc['전체', 'IC_t'])} — 앞 절반 IC t {f2(f1k.loc['앞 절반', 'IC_t'])}, 뒤 절반 {f2(f1k.loc['뒤 절반', 'IC_t'])}. "
  f"미국 월 {pc(f1u.loc['전체', '상위하위_월평균'], 2)}(t {f2(f1u.loc['전체', '상위하위_t'])}), IC t {f2(f1u.loc['전체', 'IC_t'])}. 두 시장 모두 유의하지 않다.")
P("시장 절대 필터(C·D)는 수익은 거의 그대로 두고 최대낙폭을 줄였다(한국 −92% → −80%, 미국 −61% → −50%). 한국은 2000~2026 중 44% 달을 현금으로 지냈다.")
IMG(CH / "1_누적_KR.png", 15)
IMG(CH / "1_누적_US.png", 15)

# ------------------------------------------------------------ 5. 보완 1회차
H("5. 보완 1회차 — 왜 안 됐나")
P("질문: ① 10분위로 나누면 단조로운가 ② 모멘텀 크래시가 있나 ③ 기간 블록마다 같은가 ④ 파라미터·비용을 바꾸면?")
IMG(CH / "r_10분위.png", 16.5)
dk = DEC["KR"]
P(f"한국은 뒤집힌 U자다. 6~9분위는 동일가중보다 좋고(EW 대비 t {f2(dk.loc['6분위', 'EW대비 t'])}~{f2(dk.loc['7분위', 'EW대비 t'])}) 1분위가 가장 나쁘지만(t {f2(dk.loc['1분위', 'EW대비 t'])}), "
  f"10분위(가장 많이 오른 10%)는 동일가중보다 못하다(t {f2(dk.loc['10분위', 'EW대비 t'])}). 원래 전략은 바로 이 10분위를 샀다. 미국은 분위 차이가 거의 없다.")
rows = []
for m in ["KR", "US"]:
    for _, r in CR[m].iterrows():
        rows.append([MK[m], r["구간"], int(r["개월"]), pc(r["상위하위_월평균"], 2), f2(r["t"]), pc(r["상위동일_월평균"], 2), f2(r["t2"])])
T(["시장", "상태", "개월", "상위−하위 월평균", "t", "상위−동일가중", "t"], rows, widths=[1.5, 5.5, 1.2, 2.5, 1.3, 2.5, 1.3])
P("미국은 '시장 12개월 하락 + 다음 달 반등 5% 이상'인 18개월 동안 상위−하위가 월 −11.0%(t −3.9)였다. 최악은 2009-03 한 달 −46%. 강세 상태에서는 월 +1.0%(t 2.6).")
rows = []
for m in ["KR", "US"]:
    for _, r in BL[m].iterrows():
        rows.append([MK[m], r["블록"], pc(r["상위하위_월평균"], 2), f2(r["t"]), pc(r["상위동일_월평균"], 2), f2(r["t2"])])
T(["시장", "블록", "상위−하위 월평균", "t", "상위−동일가중", "t"], rows, widths=[1.5, 2.5, 3, 1.5, 3, 1.5])
nk, nu = len(G["KR"]), len(G["US"])
ok_k = int((G["KR"]["동일가중대비 알파 t"] > 2).sum())
ok_u = int((G["US"]["동일가중대비 알파 t"] > 2).sum())
c0 = rd("2_비용_KR.csv")
c0 = c0[(c0["비용 배수"] == 0) & (c0["전략"] == "D 듀얼(종목+시장)")].iloc[0]
P(f"파라미터 격자(형성 3·6·9·12개월 × 최근 1개월 빼기 0·1 × 상위 10·20·30% × 유니버스 크기, 한국 {nk}개·미국 {nu}개): 같은 유니버스 동일가중 대비 알파 t 가 2를 넘은 조합은 한국 {ok_k}개, 미국 {ok_u}개. "
  f"상위 비율을 넓힐수록(10% → 30%) 나아졌는데, 한국은 맨 위 10분위를 희석하기 때문이다. 비용 0이어도 한국 원래 듀얼(상위 10%)은 연 {pc(c0['연수익(CAGR)'])}다.")
g = G["KR"]
best = g.sort_values("동일가중대비 알파 t", ascending=False).head(3)
P("한국 격자 상위 3개: " + "; ".join(f"{r['전략']} 형성 {int(r['형성일'])}일·빼기 {int(r['빼는일'])}일·상위 {int(r['상위비율'] * 100)}% → 알파 t {f2(r['동일가중대비 알파 t'])}" for _, r in best.iterrows()))

# ------------------------------------------------------------ 6. 보완 2회차
H("6. 보완 2회차 — 약점을 고치는 점수 비교")
P("1회차에서 나온 두 약점(한국 맨 위 과열, 미국 반등기 크래시)을 고친다고 알려진 점수 4개를 원래 점수와 비교했다. 고르는 규칙은 결과를 보기 전에 정했다: "
  "앞 절반(2000~2012)에서 '듀얼(D) 상위 20%의 동일가중 대비 알파 t'가 가장 높은 것 → 뒤 절반(2013~)에서 확인.")
B("S0 원래 12-1 / S1 변동성 조절(12-1 ÷ 252일 변동성) / S2 잔차 모멘텀(36개월 시장 회귀 잔차의 11개월 합 ÷ 잔차 표준편차) / "
  "S3 52주 고점 근접(종가 ÷ 252일 최고가) / S4 12-1 + 60일 변동성 상위 20% 제외(신호 장부 2번)")
for m in ["KR", "US"]:
    P(f"{MK[m]} — 듀얼(D) 상위 20%, 비용 후, 같은 유니버스 동일가중 대비", bold=True)
    x = SC[m]
    x = x[(x["전략"] == "D 듀얼(종목+시장)") & (x["상위비율"] == 0.2)]
    rows = []
    for sn in x["점수"].unique():
        a1 = q(x, 점수=sn, 구간="앞(2000~2012)")
        a2 = q(x, 점수=sn, 구간="뒤(2013~)")
        a0 = q(x, 점수=sn, 구간="전체")
        rows.append([sn, pc(a0["연수익(CAGR)"]), f2(a0["샤프"]), pc(a0["최대낙폭"], 0), f2(a1["동일가중대비 알파 t"]),
                     f"{pc(a2['동일가중대비 알파(연)'])} ({f2(a2['동일가중대비 알파 t'])})", f2(a0["상위하위_t"]), f2(a0["IC_t"])])
    T(["점수", "연수익", "샤프", "최대낙폭", "앞 알파 t(고르는 기준)", "뒤 알파(t)", "상위−하위 t", "IC t"], rows,
      widths=[3.4, 1.5, 1.2, 1.5, 2.6, 2.6, 1.8, 1.4])
IMG(CH / "r_점수별분위.png", 16.5)
rows = []
for m in ["KR", "US"]:
    for _, r in SCC[m].iterrows():
        rows.append([MK[m], r["점수"], int(r["반등달수"]), pc(r["반등달_상위하위"], 2), f2(r["t"]), pc(r["최악달"], 1), r["최악달날짜"]])
T(["시장", "점수", "반등 달 수", "반등 달 상위−하위", "t", "최악 달", "날짜"], rows, widths=[1.3, 4, 1.6, 2.6, 1.2, 1.8, 2.2])
P("결과: 두 시장 모두 S4 가 앞 절반 기준으로 뽑혔다(한국 t 1.64, 미국 2.21). 뒤 절반에서도 플러스(한국 연 +2.3% t 0.65, 미국 +2.8% t 1.33)지만 유의하지 않다. "
  "잔차 모멘텀(S2)은 미국 크래시를 가장 크게 줄였지만(반등 달 −11.0% → −4.4%) 수익은 늘지 않았다. 52주 고점(S3)은 한국 IC 가 앞·뒤 모두 유의(t 3.5·2.0)한 유일한 점수였다.")

# ------------------------------------------------------------ 7. 보완 3회차
H("7. 보완 3회차 — 고른 S4 를 다시 의심하기")
P("질문: ① 좋아진 게 모멘텀 덕인가 '변동성 큰 종목 빼기' 덕인가 ② 무작위로 골라도 그만큼 나오나 ③ 비용 2·3배 ④ 제외 기준을 바꾸면 ⑤ 52주 고점을 합치면?")
rows = []
for m in ["KR", "US"]:
    for _, r in Q1[m].iterrows():
        rows.append([MK[m], r["전략"], r["구간"], pc(r["연수익(CAGR)"]), f2(r["샤프"]), pc(r["최대낙폭"], 0), pc(r["알파(연)"]), f2(r["알파 t"])])
T(["시장", "비교", "구간", "연수익", "샤프", "최대낙폭", "알파(연)", "알파 t"], rows, widths=[1.2, 6, 2.4, 1.4, 1.1, 1.4, 1.4, 1.1], size=7)
P(f"① 저변동 유니버스 동일가중만으로 전체 동일가중 대비 한국 연 {pc(k['lv']['알파(연)'])}(t {f2(k['lv']['알파 t'])}), 미국 연 {pc(u['lv']['알파(연)'])}(t {f2(u['lv']['알파 t'])}). "
  f"그 위에 모멘텀(+시장 필터 같게)이 더한 몫은 한국 연 {pc(k['mm']['알파(연)'])}(t {f2(k['mm']['알파 t'])}), 미국 연 {pc(u['mm']['알파(연)'])}(t {f2(u['mm']['알파 t'])}). "
  "즉 S4 의 개선 대부분은 '변동성 큰 종목 빼기'이고, 모멘텀은 작게 보탠다.")
rows = []
for m in ["KR", "US"]:
    for _, r in Q2[m].iterrows():
        f = pc if r["항목"] != "샤프" else f2
        rows.append([MK[m], r["항목"], f(r["S4(C 시장필터)"]), f(r["무작위 중앙"]), f(r["무작위 95%"]), f"{r['백분위']:.0f}"])
T(["시장", "항목", "S4(시장 필터)", "무작위 200회 중앙", "무작위 95%", "백분위"], rows, widths=[1.5, 2, 3, 3, 3, 1.5])
P("② 같은 저변동 유니버스에서 같은 개수를 무작위로 고르면(같은 시장 필터) 200회 모두 S4 보다 낮았다(두 시장·전체와 뒤 절반 모두 백분위 100). 모멘텀 순위 자체에 정보가 있다.")
IMG(CH / "4_무작위_KR.png", 12)
rows = []
for m in ["KR", "US"]:
    for _, r in Q3[m][Q3[m]["구간"] != "앞(2000~2012)"].iterrows():
        rows.append([MK[m], int(r["비용 배수"]), pc(r["편도 비용"], 2), r["구간"], pc(r["연수익(CAGR)"]), f2(r["샤프"]), pc(r["알파(연)"]), f2(r["알파 t"])])
T(["시장", "비용 배수", "편도", "구간", "연수익", "샤프", "알파(연)", "알파 t"], rows, widths=[1.3, 1.6, 1.5, 2.4, 1.6, 1.3, 1.6, 1.3])
P("③ 연 회전율이 편도 약 3배라 비용에 민감하다. 한국은 비용 2배(편도 0.5%)면 뒤 절반 알파 t 0.25, 3배면 마이너스. 미국은 3배에서도 전체 t 1.75.")
rows = []
for m in ["KR", "US"]:
    x = Q4[m]
    for win in [20, 60, 120]:
        for pct in [0.0, 0.1, 0.2, 0.3]:
            a0 = q(x, 변동성창=win, 제외비율=pct, 구간="전체")
            a2 = q(x, 변동성창=win, 제외비율=pct, 구간="뒤(2013~)")
            rows.append([MK[m], win, f"{int(pct * 100)}%", pc(a0["연수익(CAGR)"]), f2(a0["샤프"]), f2(a0["알파 t"]), f2(a2["알파 t"])])
T(["시장", "변동성 창(일)", "제외 비율", "연수익", "샤프", "전체 알파 t", "뒤 알파 t"], rows, widths=[1.5, 2.2, 1.8, 2, 1.5, 2.2, 2.2], size=7)
P("④ 제외 비율 10~30%, 변동성 창 20~120일 모두에서 '빼지 않음(0%)'보다 나았다(18개 조합 중 18개). 제외 비율을 늘릴수록 대체로 좋아져 특정 숫자를 고른 결과는 아니다.")
rows = []
for m in ["KR", "US"]:
    for _, r in Q5[m].iterrows():
        rows.append([MK[m], r["전략"], r["구간"], pc(r["연수익(CAGR)"]), f2(r["샤프"]), pc(r["최대낙폭"], 0), f2(r["알파 t"])])
T(["시장", "점수", "구간", "연수익", "샤프", "최대낙폭", "알파 t"], rows, widths=[1.3, 6, 2.4, 1.6, 1.3, 1.6, 1.3], size=7)
P("⑤ 52주 고점과 순위를 합친 S5 는 한국 뒤 절반에서 S4 보다 나았지만(연 7.1% vs 5.5%, 알파 t 1.19 vs 0.65) 앞 절반에서는 같았다(t 1.64 vs 1.64). "
  "미국은 S4 와 비슷하다. 2회차 규칙(앞 절반 기준)으로는 S4 를 유지하고, S5 는 다음에 새 데이터로 확인할 후보로 둔다.")

# ------------------------------------------------------------ 8. 최종 성과
H("8. 최종 규칙(S4 듀얼) 성과")
for m in ["KR", "US"]:
    IMG(CH / f"4_최종_{m}.png", 15)
for m in ["KR", "US"]:
    P(f"{MK[m]} 연도별 수익 (비용 후)", bold=True)
    y = YR[m]
    rows = [[int(i)] + [pc(v) for v in y.loc[i].values] for i in y.index]
    T(["연도"] + list(y.columns), rows, widths=[1.5, 3.5, 3.5, 3.5, 3])
    s4 = y.iloc[:, 0]
    bm = y.iloc[:, 3]
    ewc = y.iloc[:, 2]
    P(f"{BN[m]}을 이긴 해 {int((s4 > bm).sum())}/{len(y)}, 유니버스 동일가중을 이긴 해 {int((s4 > ewc).sum())}/{len(y)}.")

# ------------------------------------------------------------ 9. BRAIN
H("9. WorldQuant BRAIN 수식 (미국)")
P("BRAIN 은 매일 롱숏·시장 중립으로 평가하므로 '시장 절대 필터(현금 전환)'는 수식에 넣지 않는다. 종목 쪽 신호만 옮긴다. 로컬 미국 자료는 생존편향이 있어 판정은 BRAIN 시뮬레이션에서 한다.")
T(["#", "이름", "수식"], [
    ["1", "12-1 모멘텀(기본)", "rank(ts_delay(close, 21) / ts_delay(close, 252))"],
    ["2", "고변동 감점 모멘텀(S4 순위형)", "rank(rank(ts_delay(close, 21) / ts_delay(close, 252)) - rank(ts_std_dev(returns, 60)))"],
    ["3", "변동성 조절 모멘텀(S1)", "rank((ts_delay(close, 21) / ts_delay(close, 252) - 1) / ts_std_dev(returns, 252))"],
    ["4", "52주 고점 + 모멘텀 − 변동성(S5)", "rank(rank(close / ts_max(close, 252)) + rank(ts_delay(close, 21) / ts_delay(close, 252)) - rank(ts_std_dev(returns, 60)))"],
], widths=[0.8, 4.5, 11.5])
B("S4 는 '변동성 상위 20%를 빼고' 고르는 규칙인데, BRAIN 은 순위를 비중으로 쓰므로 빼는 대신 변동성 순위를 빼서 감점하는 2번 형태로 옮겼다.")
B("시작 설정은 사용설명서 기본값(Region USA, Universe TOP3000, Delay 1, Decay 4, Neutralization Subindustry 또는 Industry)으로 하고, 로컬 검증과 같은 크기인 TOP1000 도 함께 본다.")
B("로컬에서 미국 S4 는 롱숏 상위−하위 t 1.47, IC t 1.07 로 롱숏 강도가 약하다. BRAIN 통과는 장담할 수 없다. 기준을 못 넘으면 2 → 4번 결합형 순서로 시험한다.")

# ------------------------------------------------------------ 10. 한계
H("10. 한계")
B("표본 밖 약함: S4 의 뒤 절반(2013~) 알파 t 는 한국 0.65, 미국 1.33. 개선 대부분이 '변동성 큰 종목 빼기'(신호 장부 2번, 이미 알려진 신호)에서 나온다.")
B("비용 민감: 연 회전율 편도 약 3배. 한국은 왕복 1%(비용 2배)면 표본 밖 효과가 거의 없다.")
B("여러 번 시험: 1회차 격자 102개, 2회차 점수 5개 × 비율 3개 × 시장 2개를 봤다. 고르는 규칙을 미리 정했지만 이 정도 시험 수에서 t 2 안팎은 우연과 구분하기 어렵다.")
B("미국 생존편향: us_price 에 상장폐지 종목이 빠져 있다. 모멘텀 하위(망하는 종목)가 빠지면 상위−하위가 작게 나오고, 저변동 제외 효과는 크게 나올 수 있다.")
B("코스피는 가격지수(배당 제외)라 코스피 대비 알파는 배당만큼 과대평가될 수 있다. 그래서 주 비교 대상은 같은 유니버스 동일가중으로 했다.")
B("시장 필터 때문에 한국은 44% 달이 현금이다. 2009·2020·2023 같은 급반등 해에 시장을 크게 놓쳤다.")

# ------------------------------------------------------------ 11. 결론
H("11. 결론")
B("원래 12-1 듀얼 모멘텀은 한국·미국 모두 동일가중을 못 이긴다 → 효과 없음으로 기록.")
B("한국에서 모멘텀이 안 되는 이유는 '맨 위 10%가 과열 종목'이기 때문이다. 변동성 큰 종목을 먼저 빼면 모멘텀이 두 시장 모두 플러스로 돌아선다.")
B("시장 절대 필터는 수익보다 낙폭 방어 장치다(원래 전략 최대낙폭 한국 −92% → −80%, 미국 −61% → −50%).")
B("세 기준(전체 t·앞뒤 구간·통제 후)을 모두 통과한 것은 두 가지다. ① 변동성 큰 종목 빼기: 한국 t 4.8·미국 t 2.8, 앞뒤 구간 모두 유의. "
  "② 한국 52주 고점 근접: 순위 IC t 3.9(앞 3.5·뒤 2.0). 다만 52주 고점으로 산 포트폴리오의 알파는 아직 t 1.4다.")
B("다음: BRAIN 에서 2·4번 수식 판정, 2026-12 이후 새 데이터로 S4·S5 다시 확인.")

doc.save(OUT)
print("저장:", OUT)
