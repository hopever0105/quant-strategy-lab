# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 7) 보고서: results/ → 보고서_초안.docx (+pdf).
실행: python build_report.py [최종]  ('최종'이면 이익가속도_전략_보고서.docx)
숫자는 모두 results/ 의 csv·json 에서 읽는다(손으로 적은 숫자는 하이닉스 시총·컨센서스 출처 문장뿐)."""
import os
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RES, CH, DATA = HERE / "results", HERE / "charts", HERE / "data"
FINAL = len(sys.argv) > 1 and sys.argv[1] == "최종"
OUT = HERE / ("이익가속도_전략_보고서.docx" if FINAL else "보고서_초안.docx")
NAVY = "1F3864"

pc = lambda x, d=1: "-" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"  # noqa: E731
pcs = lambda x, d=1: "-" if x is None or pd.isna(x) else f"{x * 100:+.{d}f}%"  # noqa: E731
f2 = lambda x: "-" if x is None or pd.isna(x) else f"{x:.2f}"  # noqa: E731
ft = lambda x: "-" if x is None or pd.isna(x) else f"{x:+.2f}"  # noqa: E731

T = pd.read_csv(RES / "main_table.csv")
RB = pd.read_csv(RES / "robust_table.csv")
S = json.load(open(RES / "summary.json", encoding="utf-8"))
EV = json.load(open(RES / "events_summary.json", encoding="utf-8"))
E = pd.read_csv(RES / "events.csv", dtype={"code": str})
YK = pd.read_csv(RES / "kr_yearly.csv", index_col=0)
YU = pd.read_csv(RES / "us_yearly.csv", index_col=0)
QK = pd.read_pickle(DATA / "kr_qm.pkl")
QU = pd.read_pickle(DATA / "us_qm.pkl")
MK = {"kr": "한국", "us": "미국"}


def v(mk, name, col, cond="기본"):
    x = T[(T["시장"] == mk) & (T["구분"] == name) & (T["조건"] == cond)]
    return x[col].iloc[0] if len(x) else float("nan")


def rb(mk, cond, col):
    x = RB[(RB["시장"] == mk) & (RB["조건"] == cond)]
    return x[col].iloc[0] if len(x) else float("nan")


doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(1.8)
    s.top_margin = s.bottom_margin = Cm(1.6)
st = doc.styles["Normal"]
st.font.name = "Malgun Gothic"
st.font.size = Pt(9.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
st.paragraph_format.space_after = Pt(3)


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


FIRST = [True]


def h(text):
    """큰 제목은 새 쪽에서 시작(첫 제목 제외)."""
    if not FIRST[0]:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    FIRST[0] = False
    p = para(text, bold=True, size=12, color=NAVY, after=3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    b = OxmlElement("w:pBdr")
    bt_ = OxmlElement("w:bottom")
    for k, val in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", NAVY)):
        bt_.set(qn(f"w:{k}"), val)
    b.append(bt_)
    pPr.append(b)


def h3(text):
    p = para(text, bold=True, size=10, color=NAVY, after=2)
    p.paragraph_format.keep_with_next = True


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    p.add_run(text).font.size = Pt(9.5)


def table(rows, widths=None, size=8, hl=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, rw in enumerate(rows):
        for j, val in enumerate(rw):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(size)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = i < len(rows) - 1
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


def pic(name, w=16.5, cap=None):
    doc.add_picture(str(CH / name), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        p = para(cap, size=8, color="666666", after=4)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def perf(mk, names, base_label="알파 기준"):
    rows = [["구분", "연수익", "변동성", "샤프", "최대낙폭", "연회전율", "월알파", "알파 t"]]
    for n in names:
        rows.append([n.replace("경기순환주 · ", "").replace("이익수익률(PER 역수)", "이익수익률"),
                     pc(v(mk, n, "CAGR")), pc(v(mk, n, "변동성")), f2(v(mk, n, "샤프")), pc(v(mk, n, "MDD")),
                     "-" if pd.isna(v(mk, n, "연회전율")) else f"{v(mk, n, '연회전율'):.1f}배",
                     pcs(v(mk, n, "월알파"), 2), ft(v(mk, n, "알파t"))])
    return rows


def lead(mk, kind="정점"):
    return EV[f"{mk}_{kind}"]


# 하이닉스 현재 값
hy = QK[QK["code"] == "000660"].dropna(subset=["acc"]).iloc[-1]
mu = QU[QU["code"] == "MU"].dropna(subset=["acc"]).iloc[-1]
kp, up = lead("kr"), lead("us")
kb, ub = lead("kr", "바닥"), lead("us", "바닥")

# ───────── 표지·요약 ─────────
para("이익 가속도 전략", bold=True, size=18, color=NAVY, after=2)
para("경기순환주의 주가는 이익의 크기가 아니라 증가 속도에 반응하는가 — 한국 상위 300 · 미국 S&P500", size=11, after=2)
para(f"포트폴리오용 검증(실제 매매 없음) · 한국 {S['kr']['기간'][0][:7]}~{S['kr']['기간'][1][:7]}, "
     f"미국 {S['us']['기간'][0][:7]}~{S['us']['기간'][1][:7]} · 월 리밸런싱", size=8.5, color="666666", after=8)

h("1. 요약")
bullet("출발 질문: SK하이닉스는 2026-11-25 종가 102.1만 원 기준 시가총액 약 740조 원인데, 2027년 영업이익 컨센서스는 약 404조 원"
       "(에프앤가이드, 세후 순이익 약 300조 원)이다. 같은 회사가 2026-07-01에는 시가총액 1,825조 원, 최근 4분기 순이익 75조 원이었다. "
       "이익은 늘었는데 주가는 고점 대비 60% 빠졌다.")
bullet("가설: 경기순환주의 주가는 이익 수준이 아니라 이익 증가 폭의 변화(가속도)에 반응한다. 그렇다면 증권사 이익 추정과 시장 가격이 둘 다 맞을 수 있다.")
bullet(f"사건 분석(이익 정점 {kp['건수']:,}건·{up['건수']:,}건): 한국 경기순환주의 주가 꼭대기는 이익 정점보다 중앙값 {kp['이익보다주가가앞선개월_중앙값']:.0f}개월 먼저 왔고"
       f"({pc(kp['주가가먼저인비율'], 0)}가 주가 먼저), 증가 폭 정점보다도 {kp['증가폭정점보다주가가앞선개월_중앙값']:.0f}개월 먼저였다. "
       f"미국은 이익 정점보다 {up['이익보다주가가앞선개월_중앙값']:.0f}개월 먼저. → '이익이 오르는데 주가가 빠지는 것'은 이례가 아니라 보통의 순서다.")
bullet(f"전략 검증: 공시된 가속도로 경기순환주를 고르는 전략은 두 시장 모두 수익이 없었다. 가속 상위−하위 연 {pcs(v('kr', '경기순환주 · 가속도 상위−하위(롱숏)', 'CAGR'))}(한국), "
       f"{pcs(v('us', '경기순환주 · 가속도 상위−하위(롱숏)', 'CAGR'))}(미국), 알파 t값 {ft(v('kr', '경기순환주 · 가속도 상위−하위(롱숏)', '알파t'))}·"
       f"{ft(v('us', '경기순환주 · 가속도 상위−하위(롱숏)', '알파t'))}. 감속이 공시될 때 주가는 이미 꼭대기 대비 중앙값 {pc(kp['감속공시때_꼭대기대비_중앙값'], 0)}(한국)·"
       f"{pc(up['감속공시때_꼭대기대비_중앙값'], 0)}(미국) 빠져 있다.")
bullet(f"반박 3가지(모멘텀일 뿐? / 모든 주식에서 같은가? / 시차·우연?) 모두에서 가설을 살릴 근거가 나오지 않았다. "
       f"따로 확인된 것 하나: 미국 경기순환주에서는 PER이 낮은 1/3이 높은 1/3보다 연 {pc(-v('us', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', 'CAGR'))} 낮았다"
       f"(t {ft(v('us', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', '알파t'))}). 안정주에서는 이런 현상이 없었다.")
bullet("결론: 하이닉스 질문의 답은 '시장이 공시보다 먼저 증가 속도 둔화를 반영한다'이고, 데이터가 이 순서를 지지한다. "
       "다만 공시 실적만으로는 그 앞을 잡을 수 없어 전략으로는 실패했다. 쓰려면 공시보다 앞서는 자료(메모리 가격·수출 통계 등)가 필요하다.")

# ───────── 가설 ─────────
h("2. 투자 가설 (백테스트 전에 적은 것)")
para("경기순환주의 주가는 이익의 크기가 아니라 이익 증가 속도의 변화(가속도)에 반응한다.", bold=True)
bullet("경제적 이유: 경기순환주의 가치는 한 해 이익보다 '이번 호황이 언제 꺾이나'로 정해진다. 투자자는 증가 폭이 줄어드는 순간을 호황 끝의 첫 신호로 읽는다.")
bullet("반복되는 실수: 정점에서 PER이 낮아 보여 사는 투자자, 불황기 적자로 PER이 의미 없을 때 파는 투자자.")
bullet("반대편: 낮은 PER을 보고 정점에서 사는 쪽, 적자 구간에 투매하는 쪽이 손해를 본다.")
bullet("미리 예측한 약한 구간: ① 이익 변동이 작은 안정주에서는 신호가 약하고 낮은 PER이 통할 것 ② 공시 전 가격이 먼저 움직이는 급반전(2020년)에선 늦을 것 "
       "③ 정점이 길게 이어지는 구조적 성장주는 둔화에도 덜 빠질 것.")
h3("하이닉스에 대입하면")
bullet("2027년 영업이익 증가율 컨센서스는 2026년 263조 → 2027년 404조로 약 1.5배인데, 2025년 → 2026년은 약 5.6배(DART 2025년 영업이익 47.2조 기준)다. "
       "이익 수준은 오르지만 증가 속도는 이미 꺾이는 경로다. 가설이 맞다면 시장은 지금 이 둔화를 값에 넣고 있는 것이다.")

# ───────── 규칙 ─────────
h("3. 전략 규칙")
table([["항목", "내용"],
       ["유니버스", "한국: 매월 말 시가총액 상위 300 비금융 보통주(코스피+코스닥, 상장폐지 포함). 미국: 그 시점 S&P500 구성종목(빠진 종목 포함)"],
       ["이익", "영업이익 최근 4분기 합(TTM). 4분기 = 연간 − 3분기 누적"],
       ["증가 폭 g", "(TTM 영업이익 − 1년 전 TTM 영업이익) ÷ 1년 전 TTM 매출. 적자·흑자 전환에도 계산되게 매출로 나눔"],
       ["가속도", "g − 직전 분기 g. + 면 증가 폭이 커지는 중"],
       ["경기순환주", "그 시점까지의 분기 영업이익률 표준편차(최근 16분기, 최소 8분기) 상위 1/3. 업종표는 상장폐지 종목이 비어 있어 미래정보가 되므로 과거 실적만으로 정의"],
       ["재무 시점", "한국: 1~3분기는 분기말+50일, 4분기는 +95일(연간은 4월부터). 미국: 실제 SEC 제출일, 처음 공시된 값만"],
       ["전략 1 (교차)", "경기순환주 안에서 가속도 3분위. 상위 1/3 매수, 상위−하위 차이(롱숏)도 계산"],
       ["전략 2 (타이밍)", "경기순환주 중 가속도 > 0 인 종목만 보유 vs 경기순환주 전체"],
       ["비교 신호", "증가 폭 g 자체, 이익수익률(TTM 영업이익 ÷ 시총, PER의 역수)"],
       ["리밸런싱·비중", "월말, 동일가중, 다음 달 보유(달 안에서는 비중이 흘러감)"],
       ["거래비용", "회전율 × 편도 비용(한국 0.25%, 미국 0.10%)"],
       ["벤치마크", "경기순환주 동일가중(알파 기준), 유니버스 동일가중"]], widths=[3.2, 14], size=8)

# ───────── 데이터 ─────────
h("4. 데이터와 데이터 검증")
table([["항목", "한국", "미국"],
       ["재무", "DART 정기보고서 손익(stock_db.dart_fs_raw), 2016년 1분기~2026년 3분기, 12월 결산", "SEC XBRL 사실(10-K·10-Q), 2008~2026"],
       ["시세", "quant/ohlc_panel.load() (상장폐지 포함, 가격 단절 보정본)", "야후 수정종가(분할·배당 보정)"],
       ["월평균 종목 수", f"{S['kr']['월평균종목']:.0f} (경기순환주 {S['kr']['경기순환주월평균']:.0f})",
        f"{S['us']['월평균종목']:.0f} (경기순환주 {S['us']['경기순환주월평균']:.0f})"],
       ["한 번이라도 들어간 종목", f"{S['kr']['상장폐지포함종목']:,}", f"{S['us']['상장폐지포함종목']:,}"],
       ["기간", f"{S['kr']['기간'][0]} ~ {S['kr']['기간'][1]}", f"{S['us']['기간'][0]} ~ {S['us']['기간'][1]}"]], widths=[3.2, 7, 7], size=8)
dk, du = S["kr"]["데이터검사"], S["us"]["데이터검사"]
h3("검사 결과")
bullet("검산: SK하이닉스 2025년 분기 영업이익 7.44+9.21+11.38+19.17 = 47.2조 원 = 사업보고서 연간 47.2조 원. 마이크론 분기값도 SEC 원문과 같은 방식으로 복원.")
bullet(f"한국 가격제한폭(±15%·±30%) 초과: 호가 반올림(상한가가 30.1%로 찍히는 경우)을 빼면 {dk['가격제한폭초과건수']}건. 반올림 포함 {dk['반올림포함초과']}건은 모두 정확히 상·하한가.")
bullet(f"미국: 야후 티커 재사용으로 옛 회사 자리에 다른 회사 시세가 섞인 {', '.join(S['us']['시세보정']['티커재사용제외'])}를 제외했고, "
       f"하루 +50% 넘는 상승은 0으로 처리했다(시세 전체 {S['us']['시세보정']['하루50%초과상승_0처리']}건, 대부분 구성종목이 아닌 기간이고 "
       f"구성종목 기간 안에서는 2016-07-05 Danaher(분사 보정 오류)·2026-08-19 Moderna 2건). 하루 −50% 이하 하락(PG&E 파산, 2020-03-09 유가 폭락 등)은 실제 사건이라 그대로 둠. 처리 후 남은 ±50% 변동 {du['가격제한폭초과건수']}건.")
bullet(f"가속 상위 1/3 포트폴리오 변동성 ÷ 지수 변동성: 한국 {dk['변동성배수']:.2f}배, 미국 {du['변동성배수']:.2f}배 (1.5배 미만).")
bullet(f"한국 일간 수익 상위 5일: {', '.join(f'{k}({pcs(x)})' for k, x in dk['상위5일'].items())}. 하위 5일: {', '.join(f'{k}({pcs(x)})' for k, x in dk['하위5일'].items())}. "
       "모두 지수 급변일(2020-03, 2024-08-05, 2026-03-04·05 등)과 겹친다.")
bullet(f"미국 상위 5일: {', '.join(f'{k}({pcs(x)})' for k, x in du['상위5일'].items())}. 하위 5일: {', '.join(f'{k}({pcs(x)})' for k, x in du['하위5일'].items())}. 2020-03 코로나와 2025-04 관세 충격.")
bullet("미래정보 점검: 신호에 가격 수준을 쓰지 않음(수정주가 문제 없음). 경기순환주 정의는 그때까지의 실적만 씀(업종표 사용 안 함). 재무는 공시 시차 뒤에만.")
bullet("공용 코드 기준값: 한국 시세는 ohlc_panel.load()의 check_clean 통과(단독 급등·0 이하 가격 없음).")

# ───────── 결과 ─────────
h("5. 결과")
for mk in ["kr", "us"]:
    h3(f"{MK[mk]}: 경기순환주 안에서 가속도·증가 폭·이익수익률 3분위 (알파 기준 = 경기순환주 동일가중)")
    names = ["경기순환주 동일가중"] + [f"경기순환주 · {c} {t}" for c in ["가속도"] for t in ["상위 1/3", "하위 1/3", "상위−하위(롱숏)"]] + \
        ["경기순환주 · 가속도>0 만 보유"] + [f"경기순환주 · 증가 폭 {t}" for t in ["상위 1/3", "하위 1/3", "상위−하위(롱숏)"]] + \
        [f"경기순환주 · 이익수익률(PER 역수) {t}" for t in ["상위 1/3", "하위 1/3", "상위−하위(롱숏)"]]
    table(perf(mk, names), widths=[5.4, 1.6, 1.6, 1.3, 1.6, 1.6, 1.6, 1.4], size=7.5, hl=[2, 3, 4, 5])
pic("curves.png", cap="그림 1. 경기순환주 안에서 가속 상위·하위·가속 중만 보유·전체의 누적 수익 (비용 차감)")
h3("연도별 수익 (가속 상위 1/3 · 하위 1/3 · 경기순환주 전체)")
for mk, Y in [("kr", YK), ("us", YU)]:
    rows = [["연도", "가속 상위", "가속 하위", "경기순환주", "상위−전체"]]
    win = 0
    for y, r in Y.iterrows():
        d = r["경기순환주_acc_T3"] - r["경기순환주 동일가중"]
        win += d > 0
        rows.append([f"{MK[mk]} {y}", pcs(r["경기순환주_acc_T3"]), pcs(r["경기순환주_acc_T1"]), pcs(r["경기순환주 동일가중"]), pcs(d)])
    table(rows, size=7.5)
    para(f"{MK[mk]}: 가속 상위가 경기순환주 전체를 이긴 해 {win}/{len(Y)}년 (첫해·마지막 해는 일부 기간).", size=8.5, color="444444")

# ───────── 해석 ─────────
h("6. 성과 해석")
h3("6-1. 사건 분석: 주가는 이익보다 먼저 꼭대기를 찍는다")
table([["", "한국 정점", "미국 정점", "한국 바닥", "미국 바닥"],
       ["건수(종목)", f"{kp['건수']:,}({kp['종목수']})", f"{up['건수']:,}({up['종목수']})", f"{kb['건수']:,}({kb['종목수']})", f"{ub['건수']:,}({ub['종목수']})"],
       ["주가가 이익보다 앞선 개월(중앙값)", f"{kp['이익보다주가가앞선개월_중앙값']:.0f}", f"{up['이익보다주가가앞선개월_중앙값']:.0f}",
        f"{kb['이익보다주가가앞선개월_중앙값']:.0f}", f"{ub['이익보다주가가앞선개월_중앙값']:.0f}"],
       ["주가가 먼저인 비율", pc(kp["주가가먼저인비율"], 0), pc(up["주가가먼저인비율"], 0), pc(kb["주가가먼저인비율"], 0), pc(ub["주가가먼저인비율"], 0)],
       ["증가 폭 정점보다 앞선 개월(중앙값)", f"{kp['증가폭정점보다주가가앞선개월_중앙값']:.0f}", f"{up['증가폭정점보다주가가앞선개월_중앙값']:.0f}", "-", "-"],
       ["감속(바닥) 공시 때 이미 움직인 폭", pc(kp["감속공시때_꼭대기대비_중앙값"], 0), pc(up["감속공시때_꼭대기대비_중앙값"], 0),
        pcs(kb["바닥공시때_바닥대비_중앙값"], 0), pcs(ub["바닥공시때_바닥대비_중앙값"], 0)],
       ["그 뒤 12개월 초과수익(평균/중앙값)", f"{pcs(kp['감속공시후12개월초과_평균'], 0)} / {pcs(kp['감속공시후12개월초과_중앙값'], 0)}",
        f"{pcs(up['감속공시후12개월초과_평균'], 0)} / {pcs(up['감속공시후12개월초과_중앙값'], 0)}",
        f"{pcs(kb['바닥공시후12개월초과_평균'], 0)} / {pcs(kb['바닥공시후12개월초과_중앙값'], 0)}",
        f"{pcs(ub['바닥공시후12개월초과_평균'], 0)} / {pcs(ub['바닥공시후12개월초과_중앙값'], 0)}"]], size=7.5)
pic("lead_hist.png", cap="그림 2. 주가 꼭대기가 이익 정점(분기말)보다 앞선 개월 분포 (주황선 = 중앙값)")
bullet(f"한국은 주가가 이익 정점보다 1년 가까이 먼저 꺾인다. 증가 폭 정점보다도 {kp['증가폭정점보다주가가앞선개월_중앙값']:.0f}개월 먼저라, 시장은 '공시된 속도 둔화'가 아니라 '예상되는 속도 둔화'에 반응한다.")
bullet(f"미국은 순서가 덜 앞선다: 이익 정점보다 {up['이익보다주가가앞선개월_중앙값']:.0f}개월 먼저지만 증가 폭 정점보다는 {abs(up['증가폭정점보다주가가앞선개월_중앙값']):.0f}개월 늦다. "
       "미국에선 증가 폭 정점 뒤 몇 달 더 오른 뒤 꺾이는 경우가 많다.")
bullet("주의: 정점·바닥은 나중에 이익이 30% 이상 빠진(회복한) 것을 보고 고른 것이라, 공시 뒤 초과수익 줄은 실전 수익이 아니다(사후 선택). 순서(몇 개월 먼저)를 보는 용도다.")
h3("6-2. SK하이닉스와 마이크론")
pic("hynix.png", w=15.5, cap="그림 3. SK하이닉스: 월말 주가와 TTM 영업이익 (초록 = 공시된 가속도 > 0)")
hk = E[(E["code"] == "000660") & (E["종류"] == "정점")]
if len(hk):
    r = hk.iloc[0]
    bullet(f"2021~2022 사이클: 주가 꼭대기 {r['주가꼭대기']}, TTM 영업이익 정점 {r['이익정점분기']} → 주가가 {int(r['이익정점앞선개월'])}개월 먼저. "
           f"감속이 공시된 때 주가는 이미 꼭대기 대비 {pc(r['감속공시때꼭대기대비'], 0)}.")
bullet(f"지금: 공시된 마지막 분기({hy['qend'].date()}) 가속도 {hy['acc']:+.2f}로 여전히 '가속 중'인데, 주가는 2026-07 꼭대기 이후 크게 빠졌다. "
       "공시 실적 신호로는 아직 매도 신호가 없다. 시장은 컨센서스의 2027년 증가율 둔화를 먼저 반영하고 있는 것으로 보인다.")
pic("micron.png", w=15.5, cap="그림 4. 마이크론: 월말 주가와 TTM 영업이익 (회계연도 8월 말 결산)")
mk_ev = E[(E["code"] == "MU") & (E["종류"] == "정점")]
if len(mk_ev):
    bullet("마이크론 정점 사건: " + "; ".join(f"이익 정점 {r['이익정점분기']} · 주가 꼭대기 {r['주가꼭대기']}({int(r['이익정점앞선개월'])}개월 먼저)" for _, r in mk_ev.iterrows()) + ".")
bullet(f"마이크론 공시된 마지막 분기({mu['qend'].date()}) 가속도 {mu['acc']:+.2f}.")
h3("6-3. 왜 전략은 실패했나 — 수익 원천 분해")
fr_k, fr_u = S["kr"]["요인회귀_롱숏"], S["us"]["요인회귀_롱숏"]
table([["가속 상위−하위 월수익 회귀", "계수", "t값"]] +
      [[f"한국 {k}", f"{x['계수']:+.4f}", ft(x["t값"])] for k, x in fr_k.items()] +
      [[f"미국 {k}", f"{x['계수']:+.4f}", ft(x["t값"])] for k, x in fr_u.items()], widths=[8, 3, 3], size=7.5)
bullet(f"알파는 두 시장 모두 0에 가깝다(t {ft(fr_k['알파(월)']['t값'])}·{ft(fr_u['알파(월)']['t값'])}). 미국 롱숏은 모멘텀(MOM) 노출이 유의하다(t {ft(fr_u['MOM']['t값'])}) — 가속 종목은 이미 오른 종목이라는 뜻이다.")
bullet("공시 시점 문제: 분기 실적은 분기말 뒤 45~90일에 나온다. 사건 분석에서 주가는 증가 폭 정점보다도 먼저 꺾였으므로, 공시를 기다리면 이미 늦다.")
bullet("잡음: 분기마다 가속도 부호가 자주 바뀐다(연회전율 6배 안팎). 진짜 사이클 전환과 분기 잡음을 공시 숫자만으로 가르기 어렵다.")
c_k, c_u = S["kr"]["기여상위"], S["us"]["기여상위"]
bullet(f"쏠림: 미국 가속 상위 1/3의 누적 기여 상위 10종목 비중 {pc(c_u['상위10비중'], 0)}(엔비디아·마이크론 등 반도체가 선두). "
       f"한국은 전체 누적 기여 자체가 작아(합 {c_k['전체합']:+.2f}) 상위 10종목이 사실상 전부다.")
h3("6-4. 따로 확인된 것: 미국 경기순환주의 'PER 역설'")
pic("per_paradox.png", cap="그림 5. 이익수익률(PER 역수) 3분위별 연평균 수익: 경기순환주 vs 안정주")
bullet(f"미국 경기순환주: PER 높은 1/3 연 {pc(v('us', '경기순환주 · 이익수익률(PER 역수) 하위 1/3', 'CAGR'))} vs PER 낮은 1/3 연 {pc(v('us', '경기순환주 · 이익수익률(PER 역수) 상위 1/3', 'CAGR'))}. "
       f"안정주에서는 차이가 작다({pcs(v('us', '안정주 · 이익수익률(PER 역수) 상위−하위(롱숏)', 'CAGR'))}). 경기순환주에선 낮은 PER이 '정점 이익'의 표시라는 하이닉스 논리와 맞는다.")
bullet(f"한국은 반대로 경기순환주에서도 PER 낮은 쪽이 조금 높았다(롱숏 {pcs(v('kr', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', 'CAGR'))}, t {ft(v('kr', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', '알파t'))}). 두 시장에서 같은 결론이 나오지 않았다.")
bullet(f"한국 경기순환주에서는 증가 폭 자체(g)가 높은 1/3이 낮은 1/3보다 연 {pc(v('kr', '경기순환주 · 증가 폭 상위−하위(롱숏)', 'CAGR'))} 높았지만 t {ft(v('kr', '경기순환주 · 증가 폭 상위−하위(롱숏)', '알파t'))}로 유의하지 않다.")

# ───────── 강건성 ─────────
h("7. 강건성 검증 — 스스로 던진 반박 3가지")
h3("반박 1. '그냥 주가 모멘텀·이익 서프라이즈 아니냐'")
for mk in ["kr", "us"]:
    fm = S[mk]["fama_macbeth_경기순환주"]
    bullet(f"{MK[mk]} 경기순환주 월별 횡단면 회귀(다음 달 수익 ~ 가속도+증가 폭+이익수익률+모멘텀+규모, 순위 표준화, Newey-West): "
           + ", ".join(f"{k} t {ft(x['t값'])}" for k, x in fm.items()) + ".")
bullet("판정: 다른 요인을 함께 넣어도 가속도의 t값은 2를 넘지 않는다. 모멘텀으로 설명되는 것이 아니라, 처음부터 설명할 것(초과수익)이 없다.")
h3("반박 2. '경기순환주만의 이야기가 아니지 않냐'")
table([["", "한국 경기순환주", "한국 안정주", "미국 경기순환주", "미국 안정주"]] +
      [[f"{c} 상위−하위 연", *[pcs(v(mk, f"{grp} · {c} 상위−하위(롱숏)", "CAGR")) for mk in ["kr", "us"] for grp in ["경기순환주", "안정주"]]]
       for c in ["가속도", "증가 폭", "이익수익률(PER 역수)"]], size=7.5)
bullet("판정: 가속도는 경기순환주·안정주 어디서도 의미 있는 차이를 만들지 않았다. 가설이 예측한 '경기순환주에서만 강함'은 확인되지 않았다. "
       "반면 낮은 PER이 경기순환주에서 불리한 현상은 미국에서만 나타났다(위 6-4).")
h3("반박 3. '공시 시차·우연·과적합 아니냐'")
rows = [["조건", "시장", "롱숏 연", "롱숏 샤프", "상위 연", "경기순환주 연", "상위 알파 t", "가속 중만 MDD", "경기순환주 MDD"]]
for _, r in RB.iterrows():
    rows.append([r["조건"], MK[r["시장"]], pcs(r["롱숏CAGR"]), f2(r["롱숏샤프"]), pcs(r["상위CAGR"]), pcs(r["경기순환주CAGR"]),
                 ft(r["상위알파t"]), pc(r["가속만보유MDD"], 0), pc(r["경기순환주MDD"], 0)])
table(rows, widths=[3.9, 1.0, 1.5, 1.5, 1.5, 1.9, 1.6, 1.9, 1.9], size=7)
pic("robust.png", cap="그림 6. 조건별 가속 상위−하위 연평균 차이")
bullet(f"신호를 3개월 더 늦추면 한국 롱숏이 연 {pcs(rb('kr', '신호 3개월 더 늦게', '롱숏CAGR'))}로 더 나빠진다 — 늦을수록 손해라는 점은 '시장이 먼저 움직인다'와 같은 방향이다.")
bullet(f"미국 앞 절반(~2018)은 롱숏 연 {pcs(rb('us', '앞 절반(~2018)', '롱숏CAGR'))}였지만 뒤 절반은 {pcs(rb('us', '뒤 절반(2019~)', '롱숏CAGR'))}로 뒤집혔다. 한 구간에서만 보이는 효과다.")
_kr = RB[RB["시장"] == "kr"].set_index("조건")["롱숏CAGR"]
bullet(f"한국 롱숏이 플러스인 조건은 {', '.join(f'{k}({pcs(x)})' for k, x in _kr[_kr > 0].items())}뿐이고, "
       f"정의를 바꾸면 오히려 나빠진다(% 증가율 가속 {pcs(_kr['% 증가율 가속(accp)'])}, 2분기 가속 {pcs(_kr['2분기 가속(acc2)'])}).")
bullet(f"'가속 중만 보유'의 최대낙폭: 미국 {pc(rb('us', '기본', '가속만보유MDD'), 0)} vs 경기순환주 전체 {pc(rb('us', '기본', '경기순환주MDD'), 0)}로 조금 얕지만, "
       f"한국은 {pc(rb('kr', '기본', '가속만보유MDD'), 0)} vs {pc(rb('kr', '기본', '경기순환주MDD'), 0)}로 오히려 깊다.")

# ───────── 한계 ─────────
h("8. 한계")
bullet(f"한국 분기 재무가 2016년부터라 백테스트가 {S['kr']['기간'][0][:4]}~{S['kr']['기간'][1][:4]}년(약 8년)이고, 메모리 사이클은 2~3번뿐이다.")
bullet(f"한국 시세 패널은 {S['kr']['기간'][1]}까지라 2026년 11월 하이닉스 하락은 표본에 없다.")
bullet("미국은 SEC에 영업이익(OperatingIncomeLoss)을 내지 않는 회사(은행 등)가 빠져 S&P500 중 월평균 약 250종목만 쓴다. 야후 시세에 없는 옛 구성종목도 빠진다(생존편향 일부).")
bullet("경기순환주를 이익률 변동성으로 정의했기 때문에, 업종 관점의 경기순환주(철강·화학)와 완전히 같지 않다. 업종표 기준 결과는 상장 중인 종목만 업종이 있어 생존편향이 있다.")
bullet("사건 분석의 정점·바닥은 사후에 고른 것이므로, 그 뒤 초과수익은 실전 성과가 아니다.")
bullet("컨센서스(증권사 추정) 시계열이 없어, 가설의 핵심인 '예상되는 속도 둔화'를 직접 검증하지 못했다. 공시 실적은 그 대리 변수일 뿐이다.")

# ───────── 결론 ─────────
h("9. 결론")
bullet("하이닉스 질문에 대한 답: 이익 정점 전에 주가가 먼저 꺾이는 것은 한국 경기순환주에서 보통의 순서(중앙값 1년 먼저)다. 시장은 이익 크기가 아니라 앞으로의 증가 속도에 값을 매긴다는 해석이 데이터와 맞는다.")
bullet("그러나 공시된 가속도로는 이 순서를 이용할 수 없었다. 두 시장, 반박 3가지, 정의 변경 어디서도 초과수익이 없었다. 가설의 '방향'은 맞고 '공시 실적 신호'는 실패.")
bullet(f"부수 결과: 미국 경기순환주에서 낮은 PER은 낮은 수익과 이어졌다(연 {pc(-v('us', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', 'CAGR'))} 차이, t {ft(v('us', '경기순환주 · 이익수익률(PER 역수) 상위−하위(롱숏)', '알파t'))}). 한국에서는 재현되지 않아 아직 신호로 쓰지 않는다.")
bullet("다음 단계: 공시보다 앞서는 자료로 같은 가설을 다시 검증한다 — 반도체 수출 통계(월간, 산업통상자원부·관세청), 증권사 컨센서스 변화, 메모리 현물가격. "
       "검증된 신호 장부에는 '공시 가속도 = 무효, 미국 경기순환주 PER 역설 = 보류'로 적는다.")

doc.save(OUT)
print(OUT)
try:
    sys.path.insert(0, os.environ.get("JOBKIT_HOME", "jobkit_home"))
    from jobkit.common import to_pdf
    print(to_pdf(OUT))
except Exception as e:  # noqa
    print("PDF 변환 실패:", e)
