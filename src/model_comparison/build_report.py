# -*- coding: utf-8 -*-
"""B-29 딥러닝 종합 정리 보고서. 숫자는 results/ 와 각 결과기록에서만. 같은 조건 비교 checks.py, 그림 v2_charts.py.
실행: python build_report.py 초안   /   python build_report.py 최종
"""
import os
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RES, CH = HERE / "results", HERE / "charts"
MODE = sys.argv[1] if len(sys.argv) > 1 else "초안"
OUT = HERE / ("보고서_최종.docx" if MODE == "최종" else "보고서_초안.docx")
NAVY = "1F3864"


def rd(f, **kw):
    return pd.read_csv(RES / f, encoding="utf-8-sig", **kw)


def m(s):
    return str(s).replace("-", "\u2212")


def f1(v):
    return m(f"{round(v * 100, 1) + 0.0:.1f}%")


def sg(v, n=1):
    return m(f"{round(v * 100, n) + 0.0:+.{n}f}%")


def pp(v, n=1):
    return m(f"{round(v * 100, n) + 0.0:+.{n}f}%p")


def f2(v):
    return m(f"{round(v, 2) + 0.0:.2f}")


# ------------------------------------------------------------ 문서 기본
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
st.font.size = Pt(10)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(1.8)


def H(text, lv=1, newpage=None):
    p = doc.add_heading(text, level=lv)
    for r in p.runs:
        r.font.name = "Calibri"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
        r.font.color.rgb = RGBColor.from_string(NAVY)
    p.paragraph_format.keep_with_next = True
    if (lv == 1 and newpage is None) or newpage:
        p.paragraph_format.page_break_before = True
        prev = p._element.getprevious()
        if (prev is not None and prev.tag == qn("w:p") and not "".join(prev.itertext()).strip()
                and not prev.findall(".//" + qn("w:drawing"))):
            prev.getparent().remove(prev)
    return p


def P(text, bold=False, keep=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = keep or bold
    return p


def B(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p


def shade(cell, color):
    tcPr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def T(header, rows, widths=None, size=8, hl=None):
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
    for k, rw in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(rw):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
            if hl is not None and k in hl:
                r.bold = True
                shade(cells[i], "DEEAF6")
            if i > 0 and max(len(x) for w in rows for x in str(w[i]).split('\n')) <= 17:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for rw in t.rows:
            for i, w in enumerate(widths):
                rw.cells[i].width = Cm(w)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    if len(rows) <= 30:
        for rw in t.rows[:-1]:
            for c in rw.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def IMG(f, w=16.0, cap=None):
    if cap:
        P(cap, bold=True)
    doc.add_picture(str(f), width=Cm(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER



# ------------------------------------------------------------ 자료
DK, DU = (rd(f"1_같은조건_{n}.csv").set_index("모델") for n in ("KR", "US")); GK, GU = (rd(f"2_묶음비교_{n}.csv").set_index("묶음") for n in ("KR", "US"))
BK, BU = (rd(f"3_기준_{n}.csv").set_index("이름") for n in ("KR", "US")); EK, EU = (rd(f"4_묶음_{n}.csv").set_index("묶음") for n in ("KR", "US")); CR = rd("5_상관_KR.csv", index_col=0)
ML, LG_, CA, KN = "신경망(MLP) + 시장 상태", "LightGBM + 시장 상태", "조건부 오토인코더 + 시장 상태", "KNN + 시장 상태"
ex = lambda r: f"{sg(r['초과 연'])} ({f2(r['초과 t'])})"
gx = lambda r: f"{sg(r['초과 연'])} ({f2(r['t'])})"

# ------------------------------------------------------------ 표지
H("딥러닝, 머신러닝, 간단한 규칙 비교", 1, newpage=False)
P("따로 검증했던 종목 고르기 모델 15개와 간단한 규칙 5개를 같은 조건에서 다시 맞붙인 결과")
P("검증 기간: 2005-01 ~ 2026-10 (한국 시가총액 상위 500, 상장폐지 포함 / 미국 거래대금 상위 1,000)  |  포트폴리오용 연구 자료이며 실제 매매가 아닙니다")
T(["질문", "답"], [
    ["딥러닝이 더 나은가", "아닙니다. 어떤 모델인가보다 시장 상태를 알려 주었는가가 성과를 갈랐습니다"],
    ["무엇을 쓸 것인가", "한국은 LightGBM을 중심으로 신경망을 섞습니다. 미국은 어느 모델도 쓰지 않습니다"]], widths=[4.4, 12.6], size=9.5)
T(["같은 조건, 비용 뒤\n동일가중 대비 연 초과 (t)", "한국", "미국"], [
    ["시장 상태를 쓴 모델 5개 평균", gx(GK.loc["시장 상태를 쓴 모델 평균"]), gx(GU.loc["시장 상태를 쓴 모델 평균"])],
    ["쓰지 않은 모델 10개 평균", gx(GK.loc["쓰지 않은 모델 평균"]), gx(GU.loc["쓰지 않은 모델 평균"])],
    ["두 묶음의 차이", gx(GK.loc["차이"]), gx(GU.loc["차이"])]], widths=[7.0, 5.0, 5.0], size=9, hl=[2])
P("핵심 세 가지", bold=True)
B("한국에서는 시장 상태를 쓴 모델들이 연 9%쯤 더 벌었고, 쓰지 않은 모델들은 평균 2%로 뚜렷하지 않았습니다.")
B("예측이 정확하다고 돈이 되지는 않았습니다. 모델 대부분이 피할 종목은 잘 맞혔지만, 살 종목까지 크게 맞힌 것은 시장 상태를 쓴 모델이었습니다.")
B("모델을 여러 개 묶어도 크게 나아지지 않습니다. LightGBM에 신경망을 섞은 것이 가장 나았지만 차이는 우연일 수 있는 크기입니다.")

# ------------------------------------------------------------ 1
H("1. 요약")
IMG(CH / "v2_1_all.png", 16.0, "그림 1. 20개를 같은 조건에서 비교한 연 초과 (비용 뒤, 상위 10% 매수)")
B("한국의 위쪽 네 자리는 모두 시장 상태를 쓴 모델이다. 딥러닝 둘, 머신러닝 둘이다.")
B("딥러닝이라도 시장 상태 없이 순서나 그림을 읽은 모델(CNN, LSTM)은 간단한 저변동 규칙과 다르지 않았다.")
B("미국에서는 t값 2를 넘은 것이 하나도 없다.")

# ------------------------------------------------------------ 2
H("2. 왜 다시 비교했나")
P("앞선 검증은 모델마다 기간, 매매 규칙, 들고 있는 방식이 조금씩 달랐다. 어떤 것은 매주, 어떤 것은 매달 거래했다. 그래서 숫자를 나란히 놓아도 모델의 차이인지 조건의 차이인지 알 수 없었다. 이번에는 저장해 둔 예측을 꺼내 조건을 똑같이 맞추고 다시 매매했다. 모델을 새로 학습하지 않았다.")
P("정리하기 전에 적은 가설", bold=True)
P("딥러닝이 더해 주는 것은 새로운 정보가 아니라, 이미 알려진 성질(조용한 종목, 단기 반전, 시장 상태)을 다시 찾은 것이다. 그렇다면 같은 조건에서 간단한 규칙이나 선형 모델이 같은 수익을 내야 한다.")
P("결과: 절반만 맞았다", bold=True)
B("CNN과 LSTM은 가설대로다. 저변동과 단기 반전을 빼면 남는 것이 없다.")
B(f"시장 상태를 쓴 모델은 가설과 다르다. 저변동과 단기 반전을 빼고도 한국에서 연 {sg(DK.loc[KN, '저변동·반전 뺀 뒤'])}~{sg(DK.loc[ML, '저변동·반전 뺀 뒤'])}가 남는다. 사람이 쓴 간단한 규칙도 {sg(DK.loc['시장 상태별 간단한 규칙', '저변동·반전 뺀 뒤'])}가 남지만 최대 낙폭이 {f1(DK.loc['시장 상태별 간단한 규칙', '낙폭'])}로 훨씬 깊다.")

# ------------------------------------------------------------ 3
H("3. 비교 조건")
T(["항목", "똑같이 맞춘 것"], [
    ["종목과 날짜", f"모든 모델에 예측이 있는 종목만. 한국 {int(BK.loc['동일가중', '달'])}개월(달 평균 499종목), 미국 {int(BU.loc['동일가중', '달'])}개월(1,000종목)"],
    ["매매", "매달 말 예측 상위 10%를 같은 금액으로 산다. 산 종목은 상위 30% 밖으로 밀려나면 판다"],
    ["체결·비용", "다음 날 종가. 한 번 거래할 때 한국 0.25%, 미국 0.10%"],
    ["비교 대상", "같은 종목 전부를 같은 금액으로 산 것(동일가중)"],
    ["예측", "모두 그 시점까지의 자료로만 학습해 낸 값. CNN, LSTM, 로지스틱은 3년마다, 나머지는 해마다 다시 학습했다"]], widths=[3.0, 14.0], size=8.5)
P("비교한 것", bold=True)
T(["종류", "모델", "읽는 자료"], [
    ["딥러닝", "그림을 읽는 CNN", "20일 봉차트 그림"], ["", "지표를 읽는 CNN", "15일 × 지표 15개"], ["", "LSTM 순위, LSTM 변동성", "60일 동안의 하루 자료를 순서대로"], ["", "신경망(MLP)", "종목 자료 18개 안팎, 시장 상태 있음/없음"], ["", "조건부 오토인코더", "종목 자료와 시장 상태"],
    ["머신러닝", "LightGBM, KNN, SVM", "종목 자료. LightGBM과 KNN은 시장 상태 있음/없음"], ["선형", "선형회귀, 로지스틱", "종목 자료, 60일 요약 숫자 28개"],
    ["간단한 규칙", "저변동, 52주 고점, 단기 반전, 저변동+반전", "숫자 한두 개의 순위"], ["", "시장 상태별 규칙", "200일선 위는 추세, 아래는 반등을 노리는 규칙"]], widths=[2.8, 6.4, 7.8], size=8.5)
B("시장 상태는 지수가 200일 평균보다 얼마나 위인지, 지수의 60일 변동성, 지수의 한 달 수익이다. 선형회귀는 200일 평균 위인지 아래인지만 쓴다.")
B("초과는 전략의 달 수익에서 동일가중의 달 수익을 뺀 평균을 연으로 바꾼 것이다. t값이 2를 넘으면 우연으로 보기 어렵다.")

# ------------------------------------------------------------ 4
H("4. 데이터와 검증")
T(["항목", "내용"], [
    ["자료 맞춤", "예측 20개를 합쳐도 한국 130,290행, 미국 262,000행이 유지됐다. 빠진 것은 한국 25행뿐이다"],
    ["기준", f"한국 동일가중 연 {f1(BK.loc['동일가중', '연수익'])}, 코스피 {f1(BK.loc['지수', '연수익'])} / 미국 동일가중 {f1(BU.loc['동일가중', '연수익'])}, S&P 500 ETF {f1(BU.loc['지수', '연수익'])}"],
    ["앞선 기록과 비교", f"LightGBM(시장 상태)은 각자의 규칙으로 연 18.5%였고 이번 조건에서 {f1(DK.loc[LG_, '연수익'])}다. 신경망은 두 번 모두 18.8%다"],
    ["종목", "한국은 상장폐지 종목 포함. 미국은 지금 상장된 종목만 있어 수익 수준이 실제보다 높게 나온다"]], widths=[3.2, 13.8], size=8.5)

# ------------------------------------------------------------ 5
H("5. 결과")
H("5-1. 한국: 20개 전체", 2)
o_ = DK.sort_values("초과 연", ascending=False)
row = lambda k, r: [k, m(f"{r['IC']:.3f}"), f1(r["연수익"]), f1(r["낙폭"]), f2(r["샤프"]), f"{r['회전율']:.1f}", ex(r), "" if pd.isna(r["저변동·반전 뺀 뒤"]) else f"{sg(r['저변동·반전 뺀 뒤'])} ({f2(r['저변동·반전 뺀 뒤 t'])})"]
hd = ["모델 (초과가 큰 순서)", "순위\n상관", "연수익", "최대\n낙폭", "샤프", "연\n회전율", "초과 (t)", "저변동·반전을\n뺀 뒤 (t)"]; wd = [5.4, 1.4, 1.6, 1.6, 1.3, 1.4, 2.3, 2.3]
T(hd, [row(k, r) for k, r in o_.iterrows()], widths=wd, size=8, hl=[0, 1, 2, 3])
B("순위 상관은 예측한 순서와 실제 수익의 순서가 얼마나 비슷한지다. 0.03만 넘어도 쓸 만한 편이다.")
B("시장 상태를 쓰지 않은 것 가운데는 신경망(MLP)이 가장 낫다. LightGBM보다 연 1.6% 앞서지만 t값 0.75로 뚜렷하지 않다.")

H("5-2. 정확한 예측이 돈이 되지 않은 까닭", 2, newpage=True)
IMG(CH / "v2_2_ic.png", 15.5, "그림 2. 예측 정확도와 초과 (한국, 색은 그림 1과 같음)")
B("LSTM 순위의 정확도는 0.082로 신경망(0.072)보다 높다. 그런데 초과는 \u22120.9%로 신경망(+7.3%)에 크게 못 미친다.")
IMG(CH / "v2_3_topbottom.png", 15.5, "그림 3. 가장 좋다고 본 10%와 가장 나쁘다고 본 10%의 다음 달 (한국, 비용 전)")
B("그림의 모든 모델이 나쁜 종목은 잘 골랐다. 가장 나쁘다고 본 10%는 후보 평균보다 한 달에 1.0~2.5% 못했다.")
B("좋은 종목을 고르는 힘은 다르다. LSTM과 저변동 규칙이 고른 상위 10%는 평균과 같았고, 시장 상태 없는 LightGBM과 신경망은 0.5~0.6%, 시장 상태를 쓴 네 모델은 한 달에 1.1~1.4% 더 벌었다.")
B("정확도는 전체 순서를 재는 숫자라 나쁜 종목만 잘 걸러도 높게 나온다. 사는 전략은 맨 위가 맞아야 돈이 된다.")

H("5-3. 시장 상태는 진짜 정보인가", 2, newpage=True)
P("시장 상태의 달 순서를 뒤섞어 가짜로 만든 뒤 다시 학습시키는 시험을 모델마다 이미 했다. 진짜 정보라면 성과가 떨어져야 한다.")
T(["한국 (각 모델 원래 조건)", "제대로 넣음\n알파 t값", "뒤섞음\n알파 t값"], [["신경망(MLP)", "5.71", "2.26~3.59 (일곱 번)"], ["조건부 오토인코더", "5.78", "3.99 (한 번)"], ["KNN", "4.63", "0.45 (한 번)"]], widths=[6.6, 4.4, 6.0], size=8.5)
B("세 모델 모두 떨어졌다. 뒤섞어도 남는 몫은 종목 자료가 만든 것이다.")
B("시장 상태를 알면 200일선 위에서는 조용하고 고점에 가까운 종목을, 아래에서는 크게 움직이고 많이 빠진 종목을 고른다. 앞선 신경망 검증에서 위와 아래를 거꾸로 적용하자 크게 잃었다.")
B(f"사람이 이 내용을 옮겨 쓴 규칙도 연 {ex(DK.loc['시장 상태별 간단한 규칙'])}를 더 벌었다. 다만 신경망의 결과를 보고 만든 규칙이라 실제보다 좋게 나온 숫자다.")
H("언제 벌었나", 3)
IMG(CH / "v2_4_half.png", 15.5, "그림 4. 앞 11년과 뒤 11년의 연 초과")
B(f"LightGBM과 KNN은 2016년 뒤 힘이 크게 줄었다. 신경망({sg(DK.loc[ML, '2016~ 초과'])}, t값 {f2(DK.loc[ML, '2016~ t'])})과 오토인코더({sg(DK.loc[CA, '2016~ 초과'])}, {f2(DK.loc[CA, '2016~ t'])})는 덜 줄었다.")

H("5-4. 묶으면 나아지나", 2, newpage=True)
T(["한국, 비용 뒤", "연수익", "최대 낙폭", "샤프", "초과 (t)", "2016년부터 (t)", "LightGBM 하나와\n차이 (t)"], [
    [k, f1(r["연수익"]), f1(r["낙폭"]), f2(r["샤프"]), ex(r), f"{sg(r['2016~ 초과'])} ({f2(r['2016~ t'])})", "기준" if pd.isna(r["차이 t"]) else f"{sg(r['LightGBM과 차이'])} ({f2(r['차이 t'])})"] for k, r in EK.iterrows()], widths=[4.9, 1.6, 1.9, 1.3, 2.4, 2.4, 2.5], size=8, hl=[5])
B("LightGBM과 신경망을 섞은 것이 연수익과 샤프가 가장 높다. 그러나 LightGBM 하나와의 차이는 t값 1.20으로 뚜렷하지 않다.")
B("세 개, 네 개를 묶어도 더 나아지지 않는다. 같은 자료와 같은 시장 상태를 쓰기 때문이다.")
cn = ["LightGBM", "신경망", "오토인코더", "KNN"]
T(["달별 초과의 상관 (한국)"] + cn, [[n] + [f2(v) if i != j else "" for j, v in enumerate(CR.iloc[i])] for i, n in enumerate(cn)], widths=[5.0, 3.0, 3.0, 3.0, 3.0], size=8.5)
B("KNN은 LightGBM과 0.81로 거의 같은 것을 산다. 오토인코더는 0.39로 가장 다르다.")
B(f"2016년 뒤만 보면 묶음이 LightGBM 하나보다 고르다. 어느 모델의 힘이 먼저 줄지 미리 알 수 없으므로 두 개쯤 섞어 두는 편이 안전하다.")

H("5-5. 미국: 이기는 모델이 없다", 2, newpage=True)
u_ = DU.sort_values("초과 연", ascending=False)
T(hd, [row(k, r) for k, r in u_.iterrows()], widths=wd, size=8)
B(f"시장 상태를 쓴 모델이 여기서도 위쪽에 있지만 t값 2를 넘지 못했다. 묶음의 차이는 연 {gx(GU.loc['차이'])}로 방향은 같지만 훨씬 약하다.")
B(f"60일 저변동 규칙은 초과가 {sg(DU.loc['60일 저변동', '초과 연'])}로 더 벌지는 못했다. 대신 낙폭이 {f1(DU.loc['60일 저변동', '낙폭'])}로 가장 얕고 샤프가 {f2(DU.loc['60일 저변동', '샤프'])}로 가장 높다.")
B("앞선 기록에서 미국 저변동 규칙의 t값이 2.68이었던 것은 시장이 움직인 몫을 뺀 알파로 쟀기 때문이다. 더 버는 규칙이 아니라 같은 수익을 덜 흔들리며 얻는 규칙이다.")

H("5-6. 종목 고르기가 아닌 곳의 딥러닝", 2, newpage=True)
P("이 표는 앞선 검증의 숫자를 옮긴 것이다. 하는 일이 서로 달라 줄끼리 비교하지 않는다.")
T(["하는 일", "딥러닝", "간단한 방법", "판정"], [
    ["지수의 다음 한 달 방향\n(LSTM)", "맞히는 힘이 동전보다 못함\n(AUC 한국 0.44, 미국 0.48)", "미국 200일선: 연 7.6%, 낙폭 \u221223%\n(보유 10.6%, \u221255%)", "효과 없음"],
    ["종목 변동성 예측\n(LSTM)", "순위 상관 0.684로 가장 정확\n고변동 10% 빼면 연 +1.7%", "과거 60일 변동성 0.647\n고변동 10% 빼면 연 +2.4%", "수익에는\n효과 없음"],
    ["반도체 ETF 장중 매수\n(LSTM)", "시작값에 따라 샤프 \u22120.29~0.58", "로지스틱 0.72\n변동성이 큰 날만 사면 0.94", "로지스틱 유지"],
    ["ETF 자산배분\n(MLP)", "신호 다음 날 사면 샤프 0.54", "12개월 모멘텀 0.60", "효과 없음"],
    ["짝 거래 종목 찾기\n(재무 오토인코더)", "샤프 0.05", "재무 8개 유사도 0.39", "효과 없음"]], widths=[4.2, 5.2, 5.2, 2.4], size=8.5)
B("다섯 곳 모두 딥러닝을 쓸 까닭이 없었다. 지수 방향 LSTM은 확률이 거의 늘 절반을 넘어 사실상 계속 들고 있는 것과 같았다. 지수처럼 하나만 맞히는 문제는 자료가 적어 큰 모델이 배울 것이 없었다.")
B("변동성은 LSTM이 가장 정확했지만 그 정확도가 수익으로 이어지지 않았다. 5-2와 같은 이야기다.")

# ------------------------------------------------------------ 6
H("6. 성과 해석")
B("한국의 수익은 '시장 상태에 따라 다른 성격의 종목을 산다'는 한 가지에서 나온다. LightGBM, 신경망, 오토인코더, KNN은 이것을 배우는 네 가지 방법이었다.")
B("선형회귀는 시장 상태를 넣어도 크게 나아지지 않았다. 여러 자료를 함께 보는 조합이 필요하기 때문이다.")
B("CNN과 LSTM이 읽은 모양과 순서는 도움이 되지 않았다. 지표 CNN과 LSTM은 날짜 순서를 섞어 학습시켜도 결과가 같았다. 결국 조용한 종목을 고르는 규칙이 됐다.")
H("6-1. 무엇을 쓸 것인가", 2)
T(["시장과 일", "쓸 것", "쓰지 않을 것"], [
    ["한국 월간 종목 고르기", "LightGBM과 신경망의 순위 평균 (둘 다 시장 상태 포함)", "CNN, LSTM, 시장 상태 없는 모델"],
    ["한국에서 피할 종목 거르기", "시장 상태 없는 모델로도 된다. 60일 변동성 상위 10% 빼기로 충분하다", "변동성을 맞히려고 LSTM을 쓰는 것"],
    ["미국 종목 고르기", "없음. 덜 흔들리고 싶다면 60일 저변동 규칙", "모든 모델"],
    ["지수 방향, 장중 매매", "200일선, 로지스틱", "LSTM"]], widths=[4.4, 7.4, 5.2], size=8.5)

# ------------------------------------------------------------ 7
H("7. 강건성")
hv = lambda r, c: f"{sg(r[c + ' 초과'])} ({f2(r[c + ' t'])})"
T(["연 초과 (t)", "한국\n2005~2015", "한국\n2016~2026", "미국\n2005~2015", "미국\n2016~2026"], [[k, hv(DK.loc[k], "2005~2015"), hv(DK.loc[k], "2016~"), hv(DU.loc[k], "2005~2015"), hv(DU.loc[k], "2016~")] for k in o_.index], widths=[6.2, 2.7, 2.7, 2.7, 2.7], size=8, hl=[0, 1, 2, 3])
B("한국에서 두 기간 모두 t값 2를 넘은 것은 시장 상태를 쓴 신경망과 오토인코더, 그리고 시장 상태 없는 신경망 셋이다.")
B("앞선 검증에서 시작값을 바꿔도 신경망(5.71과 5.72)과 오토인코더(5.96)의 결과는 거의 같았다. 신경망은 비용을 세 배로 해도 t값 3.73이다.")

# ------------------------------------------------------------ 8
H("8. 한계")
B("시장 상태를 쓴 모델의 설정은 앞선 검증에서 같은 기간의 결과를 보고 고른 것이다. 그래서 쓰지 않은 모델보다 유리하게 비교됐다. 시장 상태를 뒤섞는 시험으로 정보 자체는 확인했지만 9%라는 크기는 줄여 봐야 한다.")
B("네 모델은 같은 종목, 같은 기간, 거의 같은 자료를 썼다. 네 번 확인한 것이 아니라 한 사실을 네 번 본 것이다.")
B("CNN과 LSTM은 3년마다만 다시 학습해 불리했을 수 있다. 다만 한국에서 학습한 첫해의 성과가 둘째, 셋째 해보다 오히려 나빠, 오래된 학습 탓으로 보이지는 않는다.")
B("개인 PC에서 돌릴 수 있는 작은 모델만 시험했다. 훨씬 큰 모델이나 뉴스, 공시 글을 읽는 모델은 다루지 않았다.")
B("한국 종목 중에는 거래대금이 작은 것이 많다. 큰돈이 들어가면 성과가 줄어든다.")

# ------------------------------------------------------------ 9
H("9. 결론")
P("이 자료에서는 모델의 종류보다 넣어 주는 정보가 중요했다. 시장 상태를 알려 준 모델은 딥러닝이든 아니든 한국에서 통했고, 알려 주지 않은 모델은 대부분 간단한 규칙과 같았다. 미국에서는 어느 쪽도 통하지 않았다.")
T(["구분", "내용"], [
    ["판정", "새 신호 없음 (비교와 정리)\n한국: 시장 상태를 쓴 LightGBM과 신경망을 섞는 재료로 유지\n미국: 모든 모델 효과 없음"],
    ["최종 숫자", f"한국 시장 상태 모델 평균 연 {gx(GK.loc['시장 상태를 쓴 모델 평균'])}, 쓰지 않은 모델 평균 {gx(GK.loc['쓰지 않은 모델 평균'])}\nLightGBM + 신경망 연 {f1(EK.loc['LightGBM + 신경망', '연수익'])}, 최대 낙폭 {f1(EK.loc['LightGBM + 신경망', '낙폭'])}, 샤프 {f2(EK.loc['LightGBM + 신경망', '샤프'])}"],
    ["남길 사실 1", "모델을 바꾸기 전에 넣는 정보를 바꾼다"],
    ["남길 사실 2", "순위 상관만 보고 모델을 고르지 않는다. 사려는 상위 10%의 성과를 따로 본다"],
    ["다음 확인거리", "2027년부터 LightGBM과 신경망의 예측을 매달 저장해 새 자료에서 비교한다"]], widths=[3.2, 13.8], size=8.5)
H("9-1. 다시 돌리기", 2)
P("model_comparison 폴더에서 checks.py KR, checks.py US(각 1분 안팎), v2_charts.py, build_report.py를 차례로 실행한다. 예측 파일은 deep_learning_five/dl_candle_cnn, deep_learning_five/dl_indicator_grid, deep_learning_five/lstm_rank, deep_learning_five/lstm_vol, mlp_cross_section, cond_autoencoder, ml_tree_rank, ml_knn_svm, linear_vs_lightgbm 폴더의 work에 있어야 한다.")

doc.save(OUT)
print("저장:", OUT)
sys.path.insert(0, os.environ.get("JOBKIT_HOME", "jobkit_home"))
from jobkit.common import to_pdf  # noqa: E402
print("PDF:", to_pdf(OUT))
