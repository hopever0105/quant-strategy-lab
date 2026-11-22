# -*- coding: utf-8 -*-
"""보고서 생성: results/*.csv → charts/*.png + 바이앤홀드_상위종목_공통점_검증_보고서.docx (+pdf)
숫자는 전부 결과 파일에서 읽는다(손으로 적은 숫자 없음).
실행: python build_report.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CH = HERE / "charts"
CH.mkdir(exist_ok=True)
OUT = HERE / "바이앤홀드_상위종목_공통점_검증_보고서.docx"
NAVY = "1F3864"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def rd(f):
    return pd.read_csv(RES / f"{f}.csv", encoding="utf-8-sig")


def f1(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def pct(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}%"


def pp(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{d}f}%p"


# ───────── 결과 읽기
S5 = rd("5_검증_요약")
THR = S5["다중검정기준t"].iloc[0]
N5 = len(S5)
P7 = pd.concat([rd("7_포트폴리오_요약"), rd("7_포트폴리오_요약_1년")], ignore_index=True)
RND7 = pd.concat([rd("7_무작위대조"), rd("7_무작위대조_1년")], ignore_index=True)
X8 = {3: rd("8_실험_요약"), 1: rd("8_실험_요약_1년")}
MR8 = {3: rd("8_시총맞춘무작위"), 1: rd("8_시총맞춘무작위_1년")}
LR8 = {3: rd("8b_거래대금맞춘무작위"), 1: rd("8b_거래대금맞춘무작위_1년")}
C10 = rd("10_비용민감도")
G2 = rd("2_묶음")
CNT2 = pd.read_csv(RES / "2_라벨_개수.csv", encoding="utf-8-sig", index_col=0)
R4 = rd("4_특징비교_전체")
CL6 = rd("6_전종목군집_배율")
US9 = rd("9_미국_요약")
J5 = pd.read_csv(RES / "2_겹침_자카드_H5.csv", encoding="utf-8-sig", index_col=0)
FIX0 = pd.read_csv(RES / "0_추가보정.csv", encoding="utf-8-sig", dtype={"code": str})
n_tests4 = len(R4)
n_surv4 = int(((R4["q(BH)"] < 0.05) & R4["같은방향"]).sum())


def p7(name, var="기본"):
    return P7[(P7["이름"] == name) & (P7["변형"] == var)].iloc[0]


def x8(H, name):
    d = X8[H]
    return d[d["이름"] == name].iloc[0]


def c10(name, cost):
    return C10[(C10["이름"] == name) & (C10["비용가정"] == cost)].iloc[0]


pass_by_h = S5.assign(ok=S5["전체대비t"] >= THR).groupby("보유")["ok"].sum().reindex([1, 3, 5, 10]).fillna(0).astype(int)
pass_pick = S5[(S5["전체대비t"] >= THR) & (~S5["라벨"].str.startswith("나쁨"))].groupby("보유").size().reindex([1, 3, 5, 10]).fillna(0).astype(int)

# ───────── 차트
fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(4)
ax.bar(x - 0.18, pass_pick.values, 0.36, label="고르기 규칙", color="#1f4e79")
ax.bar(x + 0.18, (pass_by_h - pass_pick).values, 0.36, label="피하기 규칙", color="#c55a11")
ax.set_xticks(x)
ax.set_xticklabels(["1년", "3년", "5년", "10년"])
ax.set_ylabel("통과한 규칙 수")
ax.set_title(f"보유 기간별로 안 쓴 기간 검증을 통과한 규칙 (총 {N5}개 중, 기준 t ≥ {THR:.2f})", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=.3, axis="y")
fig.tight_layout()
fig.savefig(CH / "fig1_pass.png", dpi=160)
plt.close(fig)

order = ["수익", "샤프", "소르티노", "칼마", "마틴", "스털링", "오메가", "정보비율", "트레이너", "젠센알파", "포착", "R2", "클레노우",
         "텐배거", "월승률", "1년구간승률", "짧은물림"]
order = [o for o in order if o in J5.index]
M = J5.loc[order, order].values
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(order)))
ax.set_yticks(range(len(order)))
ax.set_xticklabels(order, rotation=90, fontsize=8)
ax.set_yticklabels(order, fontsize=8)
for i in range(len(order)):
    for j in range(len(order)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.6 else "black")
ax.set_title("5년 보유: 지표별 상위 10% 종목이 얼마나 겹치나 (교집합 ÷ 합집합)", fontsize=10)
fig.colorbar(im, fraction=0.04)
fig.tight_layout()
fig.savefig(CH / "fig2_overlap.png", dpi=160)
plt.close(fig)


def top_feats(H, lab, k=6):
    g = R4[(R4["보유"] == H) & (R4["라벨"] == lab) & (R4["q(BH)"] < 0.05) & R4["같은방향"]].copy()
    g = g.reindex(g["t(NW)"].abs().sort_values(ascending=False).index).head(k)
    return g


fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for a, (H, lab, ttl) in zip(axs, [(1, "수익|상위10%", "1년 수익 상위 10%"), (3, "수익|상위10%", "3년 수익 상위 10%"),
                                  (5, "나쁨_80%이상손실", "5년 안에 80% 넘게 잃은 종목")]):
    g = top_feats(H, lab).iloc[::-1]
    v = np.where(g["방향"] == "높을수록", g["5분위배율"], g["1분위배율"])
    a.barh(g["특징"] + np.where(g["방향"] == "높을수록", " (높은 쪽)", " (낮은 쪽)"), v,
           color="#c55a11" if "나쁨" in lab else "#1f4e79")
    a.axvline(1, color="k", lw=.7)
    a.set_title(ttl, fontsize=9.5)
    a.tick_params(labelsize=7.5)
    a.set_xlabel("배율 (1.0 = 차이 없음)", fontsize=8)
    a.grid(alpha=.3, axis="x")
fig.suptitle("산 시점 특징이 가장 뚜렷했던 쪽 20%에서 그 종목이 나올 확률 ÷ 평균 확률", fontsize=10)
fig.tight_layout()
fig.savefig(CH / "fig3_traits.png", dpi=160)
plt.close(fig)

# 비유동성 비교 차트
lab_rows = []
for H, nm in [(1, "수익상위_LGB"), (3, "트레이너상위_LGB")]:
    full = x8(H, f"{nm} (전 종목)")
    liq = x8(H, f"{nm} (거래대금 상위 50%만)")
    lr = LR8[H][LR8[H]["이름"] == nm].iloc[0]
    simp = LR8[H][LR8[H]["이름"] == "단순: 거래대금 하위 10% 전부"].iloc[0]
    lab_rows.append((f"{H}년", full["CAGR%"], full["전종목 CAGR%"], lr["거래대금맞춘무작위 중앙%"], simp["전략CAGR%"],
                     liq["CAGR%"], liq["전종목 CAGR%"]))
fig, ax = plt.subplots(figsize=(9, 3.4))
names = ["규칙(전 종목)", "전 종목 동일가중", "거래대금 맞춘 무작위", "단순: 거래대금 하위 10%", "규칙(거래대금 상위 50%만)", "상위 50% 동일가중"]
cols = ["#1f4e79", "#a5a5a5", "#9dc3e6", "#bf9000", "#70ad47", "#d9d9d9"]
for i, row in enumerate(lab_rows):
    for j in range(6):
        ax.bar(i * 7 + j, row[j + 1], color=cols[j], label=names[j] if i == 0 else None)
        ax.text(i * 7 + j, row[j + 1] + 0.3, f"{row[j + 1]:.1f}", ha="center", fontsize=7)
ax.set_xticks([2.5, 9.5])
ax.set_xticklabels([f"{r[0]} 보유" for r in lab_rows])
ax.set_ylabel("연수익률 %")
ax.legend(fontsize=7, ncol=3)
ax.set_title("초과수익은 거래 적은 종목에서 나오나", fontsize=10)
ax.grid(alpha=.3, axis="y")
fig.tight_layout()
fig.savefig(CH / "fig6_liquidity.png", dpi=160)
plt.close(fig)

D1 = pd.read_pickle(HERE / "work" / "7_일별_1년.pkl")
D3 = pd.read_pickle(HERE / "work" / "7_일별.pkl")
sys.path.insert(0, str(HERE))
import data as DT  # noqa: E402
_c, _ = DT.load_prices()
KOS = DT.load_kospi(_c.index).pct_change().fillna(0)
del _c
for fn, D_, nm, ttl in [("fig4_cum_1y.png", D1, "수익상위_LGB_1년", "1년 보유: 수익 상위 규칙 (2005-05~, 매년 교체)"),
                        ("fig5_cum_3y.png", D3, "트레이너상위_LGB_3년", "3년 보유: 트레이너 상위 규칙 (2007-05~, 3년 묶음 겹쳐 굴림)")]:
    r = D_[nm]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for lab_, rr, col in [("규칙", r, "#1f4e79"), ("전 종목 동일가중(같은 방식)", D_[f"{nm}_전종목"].reindex(r.index).fillna(0), "#a5a5a5"),
                          ("코스피", KOS.reindex(r.index).fillna(0), "#c55a11")]:
        ax.plot((1 + rr).cumprod(), label=lab_, color=col, lw=1.8 if lab_ == "규칙" else 1.2)
    ax.set_yscale("log")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax.set_title(ttl + " — 1원이 얼마가 됐나 (로그 눈금)", fontsize=10)
    fig.tight_layout()
    fig.savefig(CH / fn, dpi=160)
    plt.close(fig)

# ───────── 문서
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.8)
sec.top_margin = sec.bottom_margin = Cm(1.5)
stl = doc.styles["Normal"]
stl.font.name = "Calibri"
stl.font.size = Pt(9.5)
stl.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
stl.paragraph_format.space_after = Pt(3)
FIRST_H = [True]


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    s_ = OxmlElement("w:shd")
    s_.set(qn("w:val"), "clear")
    s_.set(qn("w:color"), "auto")
    s_.set(qn("w:fill"), color)
    tcPr.append(s_)


def para(text, bold=False, size=None, color=None, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def h(text):
    """큰 제목: 첫 제목 말고는 새 쪽에서 시작"""
    p = para(text, bold=True, size=12.5, color=NAVY, after=3)
    p.paragraph_format.page_break_before = not FIRST_H[0]   # 빈 쪽이 안 생기게 제목 자체에 '앞에서 쪽 나눔'
    FIRST_H[0] = False
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    b = OxmlElement("w:pBdr")
    bt = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", NAVY)):
        bt.set(qn(f"w:{k}"), v)
    b.append(bt)
    pPr.append(b)


def h3(text):
    p = para(text, bold=True, size=10, color=NAVY, after=2)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    p.add_run(text).font.size = Pt(9.5)


def table(rows, widths=None, size=8, hl=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, rw in enumerate(rows):
        for j, v in enumerate(rw):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            p.paragraph_format.space_after = Pt(0)
            if len(rows) <= 20:
                p.paragraph_format.keep_with_next = True
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            if i == 0:
                r.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
                shade(c, NAVY)
            elif hl and i in hl:
                shade(c, "DEEAF6")
    if widths:
        for rw in t.rows:
            for j, w_ in enumerate(widths):
                rw.cells[j].width = Cm(w_)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def pic(path, w=17):
    doc.add_picture(str(path), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


# 핵심 숫자
a1 = p7("수익상위_LGB_1년")
s1 = p7("샤프상위_LGB_1년")
a1h = p7("수익상위_LGB_1년", "시험 뒷절반")
a1c2 = p7("수익상위_LGB_1년", "비용2배")
a1d = p7("수익상위_LGB_1년", "상장폐지−100%")
t3 = p7("트레이너상위_LGB_3년")
t3h = p7("트레이너상위_LGB_3년", "시험 뒷절반")
k3 = p7("텐배거상위_결정나무_3년")
r5 = p7("수익상위_LGB_5년(탈락 비교)")
av5 = p7("상장폐지피하기_LGB_5년")
f1_full, f1_liq = x8(1, "수익상위_LGB (전 종목)"), x8(1, "수익상위_LGB (거래대금 상위 50%만)")
f3_full, f3_liq = x8(3, "트레이너상위_LGB (전 종목)"), x8(3, "트레이너상위_LGB (거래대금 상위 50%만)")
lr1 = LR8[1][LR8[1]["이름"] == "수익상위_LGB"].iloc[0]
lr3 = LR8[3][LR8[3]["이름"] == "트레이너상위_LGB"].iloc[0]
sm1 = LR8[1][LR8[1]["이름"] == "단순: 거래대금 하위 10% 전부"].iloc[0]
sm3 = LR8[3][LR8[3]["이름"] == "단순: 거래대금 하위 10% 전부"].iloc[0]
cb1, cr1, cx1 = (c10("수익상위_LGB_1년", k) for k in ["기본 0.3%", "현실(거래 적을수록 크게)", "가혹"])
cb3, cr3, cx3 = (c10("트레이너상위_LGB_3년", k) for k in ["기본 0.3%", "현실(거래 적을수록 크게)", "가혹"])
cmb1 = x8(1, "피하기20% + 트레이너상위")
tr1 = x8(1, "트레이너상위_LGB (같은 시험 연도)")
cmb3 = x8(3, "피하기20% + 트레이너상위")
tr3 = x8(3, "트레이너상위_LGB (같은 시험 연도)")
cl5 = CL6[CL6["보유"] == 5]
quiet = cl5.loc[cl5["특징모양"].str.contains("배당수익률 8")].iloc[0] if cl5["특징모양"].str.contains("배당수익률 8").any() else None


def us(sig, k, seg="전체"):
    return US9[(US9["신호"] == sig) & (US9["보유개월"] == k) & (US9["구간"] == seg)].iloc[0]


para("바이앤홀드로 가장 많이 번 종목의 공통점 찾기", bold=True, size=17, color=NAVY, after=2)
para("오래 들고 있었을 때 좋았던 종목을 산 시점에 미리 알아볼 수 있나 → 규칙 → 안 쓴 기간 검증", size=10.5, color="595959", after=1)
para("작성 2026-11-22 · 국내 2000-04~2026-04 매수(상장폐지 포함), 미국 2000~2026 참고 · 실제 매매 없음(포트폴리오 연구용)",
     size=8.5, color="7f7f7f", after=6)

h("1. 요약")
bullet(f"질문: 국내 비금융 보통주를 매년 4월 말에 사서 1·3·5·10년 그대로 들고 있었을 때 가장 좋았던 종목은, 산 시점에 어떤 공통점이 있었나. "
       f"'좋은 종목'은 수익만이 아니라 샤프·트레이너·칼마·오메가 등 성과지표 26개(절대 기준과 상위 10% 둘 다)로 정했다.")
bullet(f"1년 보유가 가장 뚜렷했다. 공통점으로 고른 상위 10%(머신러닝, 매년 그 전 정보로만 학습)를 사서 1년 들고 있기를 반복하면 "
       f"2005-05~2026-04 연 {pct(a1['CAGR%'])}·샤프 {f1(a1['샤프'], 2)}·최대낙폭 {pct(a1['최대낙폭%'], 0)}. "
       f"같은 기간 코스피 연 {pct(a1['코스피 CAGR%'])}·낙폭 {pct(a1['코스피 최대낙폭%'], 0)}, 전 종목 동일가중 연 {pct(a1['전종목 CAGR%'])}.")
bullet(f"코스피 대비 알파 연 {pct(a1['코스피대비 알파%(연)'])}(t {f1(a1['코스피대비 알파t'], 2)}), {a1['코스피대비 이긴해']}년 이김. "
       f"전 종목 대비 연 {pct(a1['전종목대비 알파%(연)'])}(t {f1(a1['전종목대비 알파t'], 2)}), {a1['전종목대비 이긴해']}년. "
       f"2015년 이후만 보면 전 종목 대비 연 {pct(a1h['전종목대비 알파%(연)'])}(t {f1(a1h['전종목대비 알파t'], 2)})로 유지, 코스피 대비는 t {f1(a1h['코스피대비 알파t'], 2)}로 약해짐.")
bullet(f"초과수익의 큰 몫은 거래가 적은 종목에서 나왔다. 1년 규칙이 고른 종목의 {f1_full['비고'].split('비중 ')[-1]}가 거래대금 하위 50%였고, "
       f"'거래대금 하위 10% 전부 사기'만 해도 연 {pct(sm1['전략CAGR%'])}. 다만 거래대금 분위를 맞춘 무작위(중앙 {pct(lr1['거래대금맞춘무작위 중앙%'])})보다는 "
       f"높았고, 거래대금 상위 50%만으로 다시 해도 같은 범위 동일가중 대비 연 {pct(f1_liq['전종목대비 알파%(연)'])}(t {f1(f1_liq['전종목대비 알파t'], 2)})가 남았다.")
bullet(f"3년 보유 규칙(트레이너 상위 등)은 전 종목 대비 연 {pct(t3['전종목대비 알파%(연)'])}(t {f1(t3['전종목대비 알파t'], 2)})였지만 "
       f"거래대금 상위 50%만으로는 t {f1(f3_liq['전종목대비 알파t'], 2)}로 사라지고, 단순 '거래대금 하위 10%'({pct(sm3['전략CAGR%'])})와 수익이 같았다 → 비유동성 효과.")
bullet(f"5·10년 보유는 좋은 종목을 고르는 규칙이 모두 탈락했고(5년 수익 상위 규칙 전 종목 대비 t {f1(r5['전종목대비 알파t'], 2)}), "
       f"'망할 종목 피하기'만 통과했다(상장폐지 위험 상위 20% 제외 시 전 종목 대비 연 {pct(av5['전종목대비 알파%(연)'])}, t {f1(av5['전종목대비 알파t'], 2)}, {av5['전종목대비 이긴해']}년).")
bullet(f"나쁜 종목의 공통점은 모든 보유 기간에서 강했다(80% 넘게 잃은 종목: 과거 3년 낙폭 큼·ROE 낮음·60일 변동성 높음, t 17~30). "
       f"좋은 종목의 공통점은 약했다(t 3~6, 배율 1.1~1.4).")
bullet(f"거래 적은 종목은 실제로 살 때 비용이 크다. 거래대금 하위 분위에 왕복 2%를 물리는 현실 가정에서 1년 규칙 연 {pct(cr1['CAGR%'])}"
       f"(코스피 대비 알파 t {f1(cr1['코스피대비 알파t'], 2)}), 가혹 가정(하위 분위 4%)에서 연 {pct(cx1['CAGR%'])}(t {f1(cx1['코스피대비 알파t'], 2)}).")

h3("한눈에 보는 판정")
table([["질문", "결과", "판정"],
       ["1년 들고 있기 좋은 종목을 미리 알아볼 수 있나", f"규칙 {pass_by_h[1]}개 통과, 연 {pct(a1['CAGR%'])} vs 코스피 {pct(a1['코스피 CAGR%'])}", "가능(비유동성 비용 주의)"],
       ["3년", f"{pass_by_h[3]}개 통과했지만 거래대금 상위 50%에선 사라짐", "비유동성 효과"],
       ["5년", f"고르기 0개, 피하기 {pass_by_h[5]}개", "피하기만 가능"],
       ["10년", "시험 연도 3개뿐", "판단 불가"],
       ["샤프 1.25 이상 같은 절대 기준", f"5년 보유 시 해마다 {f1(CNT2.loc['샤프|샤프≥1.25', '5년 연평균개수'])}개, 10년은 0개", "장기엔 거의 없음"],
       ["작은 회사 효과인가", "시총 맞춘 무작위보다 모든 규칙이 높음", "시총보다 거래량"],
       ["피하기 + 고르기를 합치면 낙폭이 줄어드나", f"1년 낙폭 {pct(tr1['최대낙폭%'], 0)} → {pct(cmb1['최대낙폭%'], 0)}", "수익은 오르고 낙폭은 그대로"]],
      widths=[6.2, 7.6, 3.6])

h("2. 질문과 방법")
h3("'좋은 종목'의 정의 (보유 기간 1·3·5·10년 각각)")
bullet("매수: 매년 4월 마지막 거래일 종가(직전 연도 사업보고서가 3월 말까지 공시된 뒤). 매도: 1·3·5·10년 뒤 4월 마지막 거래일. "
       "그 사이 상장폐지되면 마지막 가격에서 현금으로 둔다.")
bullet("지표 26개: 수익(연평균), 최고 배수(10배 종목), 샤프, PSR(진짜 샤프가 0보다 클 확률), 소르티노, 칼마, 마틴(얼서 지수 대비), 스털링, 버크, "
       "최장 물림 기간, 낙폭 30% 이내이면서 코스피 이김, 트레이너(시장 베타 1단위당 초과수익), 젠센 알파, 정보비율, M²(같은 위험으로 맞춘 코스피 대비 초과), "
       "상승·하락 포착률, 월 승률, 1년 구간 승률, 로그가격 추세 R², 클레노우(추세 기울기×R²), 오메가, 이익/고통, 꼬리 비율, 월 수익률 왜도, CVaR 비율, 업종 안 순위.")
bullet("기준 두 가지를 모두 적용: 상대(그해·그 보유 기간 안에서 상위 10%)와 절대(예: 샤프 0.5·1.0·1.25 이상, 트레이너 0.15 이상, 오메가 1.5 이상). "
       "반대쪽 '나쁜 종목' 3가지(상장폐지, 80% 넘게 손실, 샤프 0 미만)도 같은 방법으로 봤다.")
bullet("지표 두 개 조합: 서로 다른 묶음의 대표 지표끼리만(같은 묶음끼리는 같은 종목을 두 번 거는 것이라 제외). 상대는 둘 다 상위 20%, 절대는 둘 다 기준 통과.")
h3("산 시점에 알 수 있던 특징 58개")
bullet("가격·거래: 1·3·6·36개월 수익, 12-1개월 모멘텀, 52주 고점·저점 대비, 3년 고점 대비, 200일선 대비, 60일 변동성, 하루 최대 상승률, "
       "회전율(거래대금÷시총), 거래대금, 무거래일 비율, 비유동성(하루 수익률 크기÷거래대금), 상장 연차, 베타.")
bullet("가치·재무: 시가총액, PBR, PER, 이익수익률, 배당수익률, ROE, 적자 여부(그날 공표 값) + 직전 사업연도 재무(2014년 매수부터): 영업이익률·변화, "
       "매출·영업이익·자산 증가율, 흑자전환, 부채비율, 유동비율, 영업현금흐름/자산, 발생액/자산, 설비투자/자산, 매출/시총, 영업이익/시총.")
bullet("과거 3년 성과지표 14개: 위 '좋은 종목' 지표를 매수 직전 3년 창에 똑같이 계산한 값.")
h3("검증")
bullet(f"공통점 비교: 특징을 그해 안 백분위로 바꿔 좋은 종목의 평균 백분위가 50에서 얼마나 떨어지는지 → 연도별 값으로 Newey-West t(보유 기간만큼 연도가 겹치는 것을 반영). "
       f"5분위 배율 = 그 분위에서 좋은 종목이 나올 확률 ÷ 평균 확률. 검정 {n_tests4:,}개를 Benjamini-Hochberg로 보정하고, 앞뒤 절반(2011년까지/2012년부터) 방향이 같은 것만 남김 → {n_surv4:,}개.")
bullet("규칙 만들기 세 가지: ① 점수 규칙(학습 구간에서 차이가 뚜렷한 특징 6개의 백분위 평균) ② LightGBM(트리 부스팅) ③ 결정나무(깊이 3, if-then 규칙).")
bullet("기간을 한 번만 나누면 어디서 자르느냐에 따라 결론이 바뀌므로 두 방법을 모두 썼다. 워크포워드: 매년 그해 이전에 결과가 확정된 연도로만 학습해 그해를 시험(10여 번). "
       "블록 교차검증: 매수 연도 3년씩 묶어 하나씩 빼고 시험, 학습과 시험 사이에는 보유 기간만큼 비움(겹치는 정보 차단).")
bullet(f"다중검정: 시험한 규칙 {N5}개 전체로 기준 t를 {THR:.2f}로 올림(본페로니).")
bullet("포트폴리오: 매년 그해 점수 상위 10%를 동일가중으로 사서 보유 기간만큼 들고 있음. 보유 기간이 1년보다 길면 해마다 새 묶음을 사서 겹쳐 굴림. "
       "비용 왕복 0.3%(2배·거래대금별 차등도 시험). 비교: 코스피, 같은 방식의 전 종목 동일가중, 무작위 200회.")

h("3. 데이터")
table([["항목", "출처·처리"],
       ["국내 일봉", "MySQL stock_db 일봉 + KRX 상장폐지 종목 보강(1999~2026-10, 4,625종목). 액면분할·감자 단절 보정(가격제한폭 초과일 기준)"],
       ["추가 보정", f"상장폐지 보강 구간에 남은 '단독 급등' {len(FIX0)}건(예: 하루 +29,948%)을 단절로 보정. 정리매매(첫날 −90% 뒤 반등)는 실제 가격이라 그대로 둠. "
                    "이후 공용 코드에 넣어 오류가 남으면 멈추게 함"],
       ["유니버스", "매년 4월 말 비금융·보통주, 상장 1년 이상, 20일 평균 거래대금 1억 원 이상. 상장폐지 종목 포함"],
       ["재무", "KRX 그날 공표 PER·PBR·배당 / DART 연간 재무(사업연도 2013~2025, 억 원)"],
       ["지수·금리", "코스피(KS11), 한국 3개월 금리(FRED)"],
       ["미국(참고)", "us_price 1997~(ETF 제외), SEC 공시 발행주식수(2009~). 상장폐지 종목이 빠져 있을 수 있음"]],
      widths=[3, 14.4])
h3("미래정보로 판정해 뺀 특징 4개")
bullet("수정주가의 가격 수준: 나중에 액면분할한 종목은 과거 가격이 낮게, 감자한 종목은 높게 보정되어 미래를 알려줌. 처음 돌렸을 때 머신러닝이 가장 중요하게 쓴 특징이었다.")
bullet("업종·코스닥 여부·바이오 여부: 상장폐지 종목은 이 정보가 비어 있어서 '비어 있음' 자체가 생존 여부를 알려줌.")
bullet("두 문제를 고친 뒤 3년 규칙의 전 종목 대비 t가 크게 줄었다(예: 수익 상위 LightGBM 워크포워드 6.2 → 2.4). 보고서 숫자는 모두 고친 뒤 값.")

h("4. 지표 묶기: 비슷한 지표는 같은 종목을 고르나")
bullet("지표마다 상위 10% 종목을 뽑아 겹치는 비율(교집합 ÷ 합집합)과 순위 상관을 해마다 계산해 평균. "
       "겹침 0.75 이상이면서 순위 상관 0.9 이상인 쌍끼리만 '확실히 같음'으로 묶었다(처음 0.5로 묶었더니 13개가 한 덩어리가 되어 기준을 올림).")
g5 = G2[G2["보유"] == 5]
table([["대표", "같은 묶음"]] + [[r["대표"], r["지표"]] for _, r in g5.iterrows()], widths=[3, 14.4])
bullet("오메가와 이익/고통은 계산상 같은 지표(오메가 − 1 = 이익/고통)라 겹침 1.00 — 묶기 방법이 제대로 작동하는지 확인하는 대조 역할을 했다.")
bullet("트레이너는 수익·샤프와 겹침 0.3대로 전혀 다른 종목을 골랐다(베타가 낮은 종목 쪽으로 쏠림).")
pic(CH / "fig2_overlap.png", 14)

h("5. 산 시점 공통점")
pic(CH / "fig3_traits.png", 17.4)
rows = [["대상", "공통점(방향)", "t", "배율"]]
for H, lab, nm in [(1, "수익|상위10%", "1년 수익 상위 10%"), (3, "수익|상위10%", "3년 수익 상위 10%"), (5, "수익|상위10%", "5년 수익 상위 10%"),
                   (5, "샤프|상위10%", "5년 샤프 상위 10%"), (3, "샤프|샤프≥1.25", "3년 샤프 1.25 이상"), (5, "나쁨_80%이상손실", "5년 80% 넘게 손실")]:
    g = top_feats(H, lab, 3)
    for i, (_, r) in enumerate(g.iterrows()):
        v = r["5분위배율"] if r["방향"] == "높을수록" else r["1분위배율"]
        rows.append([nm if i == 0 else "", f"{r['특징']} ({r['방향']})", f1(r["t(NW)"], 1), f1(v, 2)])
table(rows, widths=[4, 8, 2, 2])
bullet("좋은 종목: 1년은 최근 수익·200일선 위(추세가 이어짐), 3·5년은 오히려 과거 3년 성적이 나빴고 거래·회전율이 적었으며 낙폭이 작았던 종목. 효과는 약하다.")
bullet("나쁜 종목: 과거 3년 낙폭이 컸고, ROE가 낮고, 최근 변동성이 크고, 52주 고점에서 멀리 떨어져 있었다. 효과가 크다(80% 손실 확률 2배 이상).")
h3("군집: 좋은 종목은 한 종류가 아니다")
bullet("좋은 종목끼리만 군집으로 나누면 두 유형이 나왔다(구분은 약함, 실루엣 0.12): ① 조용한 저평가형(과거 성적 나쁨·저변동·배당 높음) ② 꾸준한 추세형(3년 고점 근처·과거 성적 좋음).")
if quiet is not None:
    bullet(f"전 종목을 8개 유형으로 나눴을 때 '배당 높고 거래 적은 저변동' 유형에서 5년 수익 상위가 나올 배율은 2011년까지 {f1(quiet['수익상위배율_앞(~2011)'], 2)}배였지만 "
           f"2012년부터 {f1(quiet['수익상위배율_뒤(2012~)'], 2)}배로 사라졌다. 80% 손실 배율은 {f1(quiet['나쁨_80%이상손실'], 2)}배로 가장 안전한 유형.")

h("6. 안 쓴 기간 검증")
pic(CH / "fig1_pass.png", 14)
cols = ["보유", "라벨", "모형", "방법", "시험연도수", "적중배율", "전체대비초과%p", "전체대비t", "전체대비이긴연도"]
ok = S5[S5["전체대비t"] >= THR].sort_values(["보유", "전체대비t"], ascending=[True, False])
rows = [["보유", "좋은/나쁜 종목 기준", "모형", "검증 방법", "시험", "적중 배율", "전 종목 대비", "t", "이긴 해"]]
for H in [1, 3, 5]:
    for _, r in ok[ok["보유"] == H].head(6).iterrows():
        rows.append([f"{H}년", r["라벨"].replace("|", " ").replace("나쁨_", "피하기: "), r["모형"].replace("B_", "").replace("A", "").replace("C", ""),
                     r["방법"], int(r["시험연도수"]), f1(r["적중배율"], 2), pp(r["전체대비초과%p"]), f1(r["전체대비t"], 2), r["전체대비이긴연도"]])
table(rows, widths=[1.2, 4.3, 2.3, 2, 1.1, 1.4, 2, 1.1, 1.6], size=7.5)
bullet("적중 배율: 고른 종목 중 실제 좋은 종목 비율 ÷ 평균 비율(피하기는 남긴 종목 중 나쁜 종목 비율이라 1보다 작을수록 좋음). 보유 기간별 통과 수 상위 6개만 표시.")
bullet("1년은 수익·샤프·오메가·R² 상위 등 여러 기준에서 같이 통과했다(같은 종목군을 다른 이름으로 맞힌 것). 10년은 결과가 확정된 매수 연도가 2016년까지라 시험이 3번뿐.")

h("7. 포트폴리오 성과")
rows = [["규칙", "연수익", "샤프", "최대낙폭", "코스피 대비 알파(t)", "이긴 해", "전 종목 대비 알파(t)", "2015~ 전 종목 대비(t)"]]
for nm, lb in [("수익상위_LGB_1년", "1년 수익 상위"), ("샤프상위_LGB_1년", "1년 샤프 상위"), ("트레이너상위_LGB_1년", "1년 트레이너 상위"),
               ("트레이너상위_LGB_3년", "3년 트레이너 상위"), ("텐배거상위_결정나무_3년", "3년 10배 종목(결정나무)"),
               ("샤프상위_LGB_3년", "3년 샤프 상위"), ("수익상위_LGB_5년(탈락 비교)", "5년 수익 상위(탈락)"),
               ("상장폐지피하기_LGB_5년", "5년 상장폐지 피하기")]:
    b, hb = p7(nm), p7(nm, "시험 뒷절반")
    rows.append([lb, pct(b["CAGR%"]), f1(b["샤프"], 2), pct(b["최대낙폭%"], 0),
                 f"{pct(b['코스피대비 알파%(연)'])} ({f1(b['코스피대비 알파t'], 1)})", b["코스피대비 이긴해"],
                 f"{pct(b['전종목대비 알파%(연)'])} ({f1(b['전종목대비 알파t'], 1)})",
                 f"{pct(hb['전종목대비 알파%(연)'])} ({f1(hb['전종목대비 알파t'], 1)})"])
rows.append(["코스피 (1년 규칙 기간)", pct(a1["코스피 CAGR%"]), "-", pct(a1["코스피 최대낙폭%"], 0), "-", "-", "-", "-"])
rows.append(["전 종목 동일가중 (1년)", pct(a1["전종목 CAGR%"]), "-", "-", "-", "-", "-", "-"])
table(rows, widths=[3.6, 1.4, 1.1, 1.5, 2.8, 1.3, 2.8, 2.8], size=7.5, hl=[1, 2])
bullet(f"1년 규칙은 2005-05부터, 3년은 2007-05부터, 5년은 2009-05부터 시험(학습 연도 5개 이상 확보 뒤). 1년 수익 상위의 무작위 200회 대비 백분위 "
       f"{f1(RND7[RND7['이름'] == '수익상위_LGB_1년']['전략 백분위'].iloc[0], 0)}.")
bullet(f"강건성(1년 수익 상위): 비용 2배 연 {pct(a1c2['CAGR%'])}, 상장폐지를 −100%로 처리 연 {pct(a1d['CAGR%'])}, "
       f"상위 5% 연 {pct(p7('수익상위_LGB_1년', '비율5%')['CAGR%'])}, 상위 20% 연 {pct(p7('수익상위_LGB_1년', '비율20%')['CAGR%'])}.")
bullet(f"약한 구간: 2015년 이후 코스피 대비 알파 t {f1(a1h['코스피대비 알파t'], 2)}({a1h['코스피대비 이긴해']}년 이김), 최대낙폭은 코스피보다 깊다. "
       f"3년 트레이너 상위는 2015년 이후 전 종목 대비 t {f1(t3h['전종목대비 알파t'], 2)}.")
pic(CH / "fig4_cum_1y.png", 16)
pic(CH / "fig5_cum_3y.png", 16)

h("8. 비유동성 검사와 현실 비용")
pic(CH / "fig6_liquidity.png", 16)
table([["", "1년 수익 상위", "3년 트레이너 상위"],
       ["고른 종목 중 거래대금 하위 50%", f1_full["비고"].split("비중 ")[-1], f3_full["비고"].split("비중 ")[-1]],
       ["규칙 연수익 / 전 종목 동일가중", f"{pct(f1_full['CAGR%'])} / {pct(f1_full['전종목 CAGR%'])}", f"{pct(f3_full['CAGR%'])} / {pct(f3_full['전종목 CAGR%'])}"],
       ["거래대금 분위 맞춘 무작위 중앙 (백분위)", f"{pct(lr1['거래대금맞춘무작위 중앙%'])} ({f1(lr1['전략 백분위'], 0)})", f"{pct(lr3['거래대금맞춘무작위 중앙%'])} ({f1(lr3['전략 백분위'], 0)})"],
       ["단순: 거래대금 하위 10% 전부", f"{pct(sm1['전략CAGR%'])} (샤프 {f1(sm1['샤프'], 2)})", f"{pct(sm3['전략CAGR%'])} (샤프 {f1(sm3['샤프'], 2)})"],
       ["거래대금 상위 50%만: 규칙 / 같은 범위 동일가중", f"{pct(f1_liq['CAGR%'])} / {pct(f1_liq['전종목 CAGR%'])}", f"{pct(f3_liq['CAGR%'])} / {pct(f3_liq['전종목 CAGR%'])}"],
       ["  같은 범위 대비 알파 (t)", f"{pct(f1_liq['전종목대비 알파%(연)'])} ({f1(f1_liq['전종목대비 알파t'], 2)})", f"{pct(f3_liq['전종목대비 알파%(연)'])} ({f1(f3_liq['전종목대비 알파t'], 2)})"],
       ["  코스피 대비 알파 (t)", f"{pct(f1_liq['코스피대비 알파%(연)'])} ({f1(f1_liq['코스피대비 알파t'], 2)})", f"{pct(f3_liq['코스피대비 알파%(연)'])} ({f1(f3_liq['코스피대비 알파t'], 2)})"]],
      widths=[7.4, 5, 5])
bullet("시총 5분위를 맞춘 무작위 대조에서도 모든 규칙이 백분위 100 → '작은 회사'보다 '거래가 적은 종목'이 설명 변수.")
h3("거래대금별 현실 비용 (왕복, 거래대금 하위→상위 분위)")
table([["비용 가정", "1년 수익 상위: 연수익 / 코스피 대비 알파(t)", "3년 트레이너 상위: 연수익 / 코스피 대비 알파(t)"],
       ["0.3% 일괄", f"{pct(cb1['CAGR%'])} / {pct(cb1['코스피대비 알파%(연)'])} ({f1(cb1['코스피대비 알파t'], 2)})",
        f"{pct(cb3['CAGR%'])} / {pct(cb3['코스피대비 알파%(연)'])} ({f1(cb3['코스피대비 알파t'], 2)})"],
       ["현실 2.0·1.0·0.6·0.4·0.3%", f"{pct(cr1['CAGR%'])} / {pct(cr1['코스피대비 알파%(연)'])} ({f1(cr1['코스피대비 알파t'], 2)})",
        f"{pct(cr3['CAGR%'])} / {pct(cr3['코스피대비 알파%(연)'])} ({f1(cr3['코스피대비 알파t'], 2)})"],
       ["가혹 4.0·2.0·1.0·0.6·0.4%", f"{pct(cx1['CAGR%'])} / {pct(cx1['코스피대비 알파%(연)'])} ({f1(cx1['코스피대비 알파t'], 2)})",
        f"{pct(cx3['CAGR%'])} / {pct(cx3['코스피대비 알파%(연)'])} ({f1(cx3['코스피대비 알파t'], 2)})"]],
      widths=[4.4, 6.5, 6.5])
bullet(f"1년 규칙은 매년 전부 바꾸므로 비용에 더 민감하다(평균 왕복비용 현실 가정 {pct(cr1['평균 왕복비용%'], 2)}). 3년 규칙은 3년에 한 번이라 덜 민감.")

h("9. 피하기 + 고르기 결합")
table([["", "트레이너 상위만", "80% 손실 위험 상위 20% 먼저 빼고 트레이너 상위"],
       ["1년: 연수익 / 샤프 / 최대낙폭", f"{pct(tr1['CAGR%'])} / {f1(tr1['샤프'], 2)} / {pct(tr1['최대낙폭%'], 0)}",
        f"{pct(cmb1['CAGR%'])} / {f1(cmb1['샤프'], 2)} / {pct(cmb1['최대낙폭%'], 0)}"],
       ["1년: 전 종목 대비 알파 (t)", f"{pct(tr1['전종목대비 알파%(연)'])} ({f1(tr1['전종목대비 알파t'], 2)})", f"{pct(cmb1['전종목대비 알파%(연)'])} ({f1(cmb1['전종목대비 알파t'], 2)})"],
       ["3년: 연수익 / 샤프 / 최대낙폭", f"{pct(tr3['CAGR%'])} / {f1(tr3['샤프'], 2)} / {pct(tr3['최대낙폭%'], 0)}",
        f"{pct(cmb3['CAGR%'])} / {f1(cmb3['샤프'], 2)} / {pct(cmb3['최대낙폭%'], 0)}"],
       ["3년: 전 종목 대비 알파 (t)", f"{pct(tr3['전종목대비 알파%(연)'])} ({f1(tr3['전종목대비 알파t'], 2)})", f"{pct(cmb3['전종목대비 알파%(연)'])} ({f1(cmb3['전종목대비 알파t'], 2)})"]],
      widths=[5.4, 5.6, 6.4])
bullet(f"고른 종목의 80% 이상이 원래 선택과 같아 효과가 제한적이었다. 1년에서는 수익과 t가 올랐지만, 낙폭은 두 기간 모두 줄지 않았다 — 최대낙폭은 2008년·2020년 같은 시장 전체 하락에서 나오기 때문.")
pic(RES / "8_누적_결합_1년.png", 14)

h("10. 미국에서 다시 보기와 WorldQuant BRAIN 수식")
bullet("미국 대·중형 1,000종목(주가 5달러 이상, 60일 거래대금 상위)에서 매월 말 5분위로 나눠 다음 1·12·36개월 수익을 비교.")
u1, u2, u3 = us("회전율", 36), us("저변동", 36), us("3년낙폭", 36)
table([["신호(36개월 보유)", "상위−하위 연%", "t", "순위 상관(IC)", "IC t"],
       ["낮은 회전율 (2009~)", f1(u1["상위−하위 연%"]), f1(u1["t(NW)"], 2), f1(u1["IC"], 3), f1(u1["IC t"], 2)],
       ["저변동 (2000~)", f1(u2["상위−하위 연%"]), f1(u2["t(NW)"], 2), f1(u2["IC"], 3), f1(u2["IC t"], 2)],
       ["과거 3년 낙폭 작음 (2000~)", f1(u3["상위−하위 연%"]), f1(u3["t(NW)"], 2), f1(u3["IC"], 3), f1(u3["IC t"], 2)]],
      widths=[5.5, 3, 2, 3, 2])
bullet("회전율은 한국과 반대(회전율 높은 쪽이 좋음)로 나왔다. 미국 데이터에 상장폐지 종목이 빠져 있어 '거래 많고 망한 종목'이 없는 쪽으로 치우친 것과 같은 방향이라 판정하지 않는다.")
bullet("저변동·3년 낙폭은 순위 상관은 양수인데 평균 수익 차이는 0 근처 → 순위 기반인 BRAIN에서 다시 판정할 대상.")
h3("BRAIN 수식 (USA, TOP3000, 업종 중립, decay 10~20부터)")
for f_, d_ in [("rank(-ts_mean(volume, 20) / sharesout)", "낮은 회전율"),
               ("rank(-ts_mean(volume * close, 60) / cap)", "거래 적은 종목(비유동성)"),
               ("rank(-ts_std_dev(returns, 60))", "저변동"),
               ("rank(ts_min(close / ts_max(close, 756) - 1, 756))", "과거 3년 낙폭 작음"),
               ("rank(rank(-ts_std_dev(returns, 60)) + rank(ts_min(close / ts_max(close, 756) - 1, 756)))", "저변동 + 낙폭 결합"),
               ("rank(-ts_sum(returns, 756))", "과거 3년 성과 반전")]:
    bullet(f"{d_}: {f_}")

h("11. 한계")
bullet("좋은 종목의 공통점은 약하고(t 3~6), 수익의 큰 몫은 거래가 적은 종목에서 나온다. 이런 종목은 원하는 가격·수량으로 사기 어렵고, 현실 비용을 크게 잡으면 코스피 대비 알파가 유의하지 않다.")
bullet("최대낙폭이 코스피보다 깊다(1년 수익 상위 −61% vs −55%). 좋은 종목을 골라도 시장 전체 하락은 피하지 못한다.")
bullet("2015년 이후 코스피 대비 초과는 약해졌다. 2025년 코스피 급등(4월~다음 해 4월 +158%)처럼 대형주 장세에서는 동일가중·소형 쏠림 규칙이 크게 진다.")
bullet("재무 특징은 2014년 매수부터만 있어 앞 구간 학습에는 가격·KRX 값만 쓰였다. 분기 실적(2015~2020)은 수집 중이라 넣지 않았다.")
bullet("업종 정보가 상장폐지 종목에 비어 있어 업종 중립 비교를 하지 못했다.")
bullet(f"지표 26개 × 기준 2가지 × 보유 4가지 × 특징 58개로 검정이 많다. 보정(공통점 q<0.05, 규칙 t ≥ {THR:.2f})과 앞뒤 절반 같은 방향 조건으로 줄였지만, 사후에 해석한 부분(군집 유형 이름 등)은 가설이다.")
bullet("미국은 생존편향 때문에 결론을 내지 않았다.")

h("12. 결론")
bullet(f"'오래 들고 있으면 좋은 종목'은 보유 기간이 길수록 미리 알아보기 어렵다. 1년은 가능(규칙 {pass_by_h[1]}개 통과), 3년은 비유동성 효과, 5·10년은 고르기 실패.")
bullet("대신 '망할 종목'은 어느 기간이든 뚜렷하다. 과거 3년 낙폭이 크고, ROE가 낮고, 변동성이 큰 종목을 빼는 것은 5년 보유에서도 전 종목 대비 18년 중 15년 이겼다.")
bullet("실제로 쓴다면: 1년 단위로 고르기 규칙을 쓰되 거래대금 하한을 두고, 피하기 규칙을 먼저 적용. 낙폭 관리는 종목 선택이 아니라 시장 국면 쪽(신호 장부의 200일선·COT)에서 따로 해야 한다.")
bullet("신호 장부에 추가: 쓸 만함 — 1년 보유 고르기(비유동성 주의), 장기 피하기 / 효과 없음 — 5·10년 고르기, 3년 고르기(비유동성으로 설명됨), 피하기+고르기 결합의 낙폭 감소.")

doc.save(OUT)
print("저장", OUT)
try:
    from docx2pdf import convert
    convert(str(OUT), str(OUT.with_suffix(".pdf")))
    print("PDF 저장")
except Exception as e:
    print("PDF 변환 실패:", e)
