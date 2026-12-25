# -*- coding: utf-8 -*-
"""B-25 딥러닝 순위·LSTM 5종(1-8~1-12) 묶음 보고서. 숫자는 다섯 폴더 results/ 와 이 폴더 results/ 에서만. 추가 점검 checks.py, 그림 v2_charts.py.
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
            if i > 0 and max(len(x) for w in rows for x in str(w[i]).split('\n')) <= 24:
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
from functools import partial
xr = lambda p, **k: pd.read_csv(HERE.parent / p, encoding="utf-8-sig", **k)
A = pd.concat([rd("A_저변동대비_KR.csv"), rd("A_저변동대비_US.csv")]).set_index(["시장", "모델"])
BW = pd.concat([rd("B_교체주_KR.csv"), rd("B_교체주_US.csv")]).set_index(["시장", "모델", "교체 주"])
EV, AD, G5 = rd("D_고름_창길이.csv").set_index("창"), rd("D_고름_더하기.csv").set_index("설정"), rd("G_5항수식.csv").set_index(["규칙", "교체 주"])
E2 = rd("E_200일선_다른자료.csv").set_index(["지수", "기간", "규칙"])
IGS, LSS, LVS, CCS = (xr(p).set_index(["시장", "설정", "비용배수"]) for p in ("deep_learning_five/dl_indicator_grid/results/1_전략.csv", "deep_learning_five/lstm_rank/results/1_전략.csv", "deep_learning_five/lstm_vol/results/1_전략.csv", "deep_learning_five/dl_candle_cnn/results/3_r1_y21_전략.csv"))
RG = xr("deep_learning_five/lstm_regime/results/3_성과.csv").set_index(["시장", "설정"])
YC, YG, YL, YV = (xr(p, index_col=0) for p in ("deep_learning_five/dl_candle_cnn/results/2b_연도별.csv", "deep_learning_five/dl_indicator_grid/results/6_연도별_최종.csv", "deep_learning_five/lstm_rank/results/6_연도별_최종.csv", "deep_learning_five/lstm_vol/results/6_연도별_최종.csv"))
at = lambda d, k, c="동일가중 대비 알파", t="동일가중 대비 t": f"{sg(d.loc[k, c])} ({f2(d.loc[k, t])})"
NM = {"20일 저변동": "20일 저변동 (단순 규칙)", "그림 CNN": "차트 그림 CNN", "지표 CNN": "지표 격자 CNN", "LSTM": "LSTM 순위", "LSTM 변동성": "LSTM 변동성"}

# ------------------------------------------------------------ 표지
H("딥러닝 다섯 모델은 단순한 규칙을 이기는가", 1, newpage=False)
P("차트 그림, 지표 격자, 60일 흐름을 신경망에 넣어 종목 순위와 변동성, 시장 국면을 예측한 실험")
P("검증 기간: 2005-01 ~ 2026-10 (한국 시가총액 상위 500, 미국 거래대금 상위 1,000)  |  포트폴리오용 연구 자료이며 실제 매매가 아닙니다")
T(["판정", "내용"], [
    ["신경망 다섯 모델", "효과 없음. 어느 것도 '최근 20일 덜 흔들린 종목'이라는 단순 규칙을 이기지 못했습니다"],
    ["거래대금 고름 (부산물)", "보조. 순위 정보는 있지만 다른 규칙에 더하면 성과가 나빠집니다"],
    ["200일선 \u00b12% 띠 (비교 규칙)", "보조. 여섯 나라에서 모두 낙폭을 줄였지만 수익 대비 위험은 2008년에 많이 기댑니다"]], widths=[4.6, 12.4], size=9.5)
T(["한국, 하위 10% 제외, 비용 뒤", "연수익", "최대 낙폭", "동일가중 대비\n연 초과 (t)", "저변동 대비\n연 차이 (t)"], [
    [NM[k], f1(A.loc[("KR", k), "연수익"]), f1(A.loc[("KR", k), "낙폭"]), f"{sg(A.loc[('KR', k), '동일가중 대비 연'])} ({f2(A.loc[('KR', k), '동일가중 대비 t'])})",
     "기준" if k == "20일 저변동" else f"{sg(A.loc[('KR', k), '저변동 대비 연'])} ({f2(A.loc[('KR', k), '저변동 대비 t'])})"] for k in NM], widths=[5.6, 2.2, 2.4, 3.4, 3.4], size=9, hl=[0])
P("핵심 세 가지", bold=True)
B("한국에서는 신경망이 좋은 종목과 나쁜 종목의 순서를 어느 정도 맞혔습니다. 다만 그 순서는 대부분 '덜 흔들리는 종목'이라는 이미 알려진 규칙이었습니다.")
B("60일이나 15일의 날짜 순서를 뒤섞어 학습시켜도 결과가 거의 같았습니다. 신경망이 흐름의 모양을 읽은 것이 아니라 평균과 흔들림만 요약했다는 뜻입니다.")
B("변동성은 신경망이 가장 잘 맞혔지만 수익은 늘지 않았고, 시장의 오르내림은 동전 던지기보다 못 맞혔습니다.")

# ------------------------------------------------------------ 1
H("1. 요약")
T(["모델", "넣은 자료 → 맞힐 것", "결과", "판정"], [
    ["차트 그림 CNN", "20일 봉 차트 그림\n→ 다음 5일·21일 순위", "한국은 비용 전에만 이익. 이익이 0이 되는 비용이 한 번에 0.09%로 실제 0.25%보다 작다", "효과 없음"],
    ["지표 격자 CNN", "지표 15개 × 15일\n→ 다음 21일 순위", "하위 10%를 빼면 연 +2.0%지만 저변동만 써도 같다", "효과 없음"],
    ["LSTM 순위", "60일 하루 자료\n→ 다음 21일 순위", "같은 자료의 평균·표준편차만 쓴 선형 모형과 같다", "효과 없음"],
    ["LSTM 변동성", "60일 하루 자료\n→ 다음 21일 변동성", "예측은 가장 정확하다(0.68). 수익은 과거 60일 변동성보다 낮다", "효과 없음"],
    ["LSTM 국면", "지수의 60일 흐름\n→ 다음 21일 방향", "맞힌 정도 한국 0.44, 미국 0.48 (동전 던지기 0.50)", "효과 없음"]], widths=[2.8, 4.2, 7.8, 2.2], size=8.5)
IMG(CH / "v2_1_excess.png", 16.0, "그림 1. 하위 10%를 뺀 나머지를 똑같이 샀을 때 동일가중 대비 연 초과 (비용 뒤, 점선은 저변동)")
P("동일가중은 후보 종목 전부를 같은 금액으로 산 것이다. LightGBM은 다른 실험에서 만든 의사결정나무 모델로 비교용이다.")

# ------------------------------------------------------------ 2
H("2. 가설")
P("주가에는 반복되는 성질이 있다. 급하게 팔린 종목은 되돌아오고, 조용한 종목은 시끄러운 종목보다 나중 수익이 좋다. 사람은 이런 성질을 하나씩 숫자로 만들어 쓴다. 신경망은 그림이나 흐름을 통째로 보고 여러 성질의 조합을 스스로 찾을 수 있다고 기대한다.")
T(["용어", "뜻"], [
    ["CNN (합성곱 신경망)", "그림에서 이웃한 칸의 모양을 찾는 신경망. 사진 속 물건을 알아볼 때 쓴다"],
    ["LSTM", "순서가 있는 자료를 앞에서부터 읽으며 기억을 쌓는 신경망. 문장이나 시계열에 쓴다"],
    ["순위 상관", "예측한 순서와 실제 수익 순서가 얼마나 같은지. 1이면 완전히 같고 0이면 관계없다. 종목 예측에서는 0.05만 넘어도 쓸 만하다"],
    ["시드", "신경망 학습을 시작하는 임의의 값. 시드가 바뀌면 같은 자료로도 답이 달라질 수 있다"]], widths=[4.0, 13.0], size=8.5)
P("돌리기 전에 적은 예측", bold=True)
T(["번호", "예측", "확인한 곳"], [
    ["1", "매주 사고파는 모델은 비용이 이익을 다 가져간다", "5-1"],
    ["2", "신경망이 찾은 것 대부분은 저변동이고, 단순한 모형과 비슷하다", "5-2 ~ 5-4"],
    ["3", "정보는 좋은 종목 고르기보다 나쁜 종목 피하기에 몰려 있다", "5-1, 5-2"],
    ["4", "미국 대형주에서는 약하다", "5-4"],
    ["5", "시드를 바꾸면 결과가 흔들린다", "7"],
    ["6", "변동성을 더 정확히 맞혀도 수익은 늘지 않는다", "5-5"],
    ["7", "시장 국면은 자료가 적어 200일선보다 못하다. 급락 뒤 빠른 반등에서는 200일선도 손해다", "5-6, 5-7"]], widths=[1.4, 12.2, 3.4], size=8.5)

# ------------------------------------------------------------ 3
H("3. 전략 규칙")
IMG(CH / "v2_2_inputs.png", 16.0, "그림 2. 신경망에 넣은 자료의 예 (한국의 한 종목, 같은 날)")
T(["항목", "내용"], [
    ["후보", "한국은 월말 시가총액 상위 500(상장폐지 포함), 미국은 거래대금 상위 1,000에 주가 5달러 이상"],
    ["학습", "3년마다 다시 학습. 그 시점까지 결과가 나온 자료만 쓰고 5거래일을 더 비운다. 예측은 모두 학습에 안 쓴 기간"],
    ["시드", "시드 두 개의 평균 (차트 그림 5일 모델은 하나씩, 시장 국면은 열다섯 개)"],
    ["주로 본 규칙", "한 달에 한 번, 예측 순위 하위 10%를 빼고 나머지를 같은 금액으로 산다"],
    ["함께 본 규칙", "상위 10%만 산다. 산 종목은 상위 30% 밖으로 나가면 판다"],
    ["시장 국면", "오를 확률이 0.5를 넘으면 지수를 100% 들고, 아니면 현금"],
    ["체결·비용", "예측한 다음 날 종가. 한 번 거래할 때 한국 0.25%, 미국 0.10%, 지수 0.05%"]], widths=[2.8, 14.2], size=8.5)
P("성과를 비교하는 두 숫자", bold=True)
B("초과: 전략의 달 수익에서 동일가중의 달 수익을 뺀 평균. 5-4와 7장의 모델 비교에 쓴다.")
B("알파: 시장이 움직인 만큼을 뺀 초과. 덜 움직이는 전략은 알파가 초과보다 크게 나온다. 괄호 안은 t값이며 2를 넘어야 우연이 아니라고 본다.")

# ------------------------------------------------------------ 4
H("4. 데이터와 검증")
T(["항목", "내용"], [
    ["표본", "매주 마지막 거래일. 한국 672,568개, 미국 1,350,488개 (2001~2026)"],
    ["엔진 점검", "코스피 보유 연 7.07%, S&P 500 ETF 보유 연 8.15%가 직접 계산과 일치. 1,000만 원 매수 비용 25,000원과 10,000원 일치"],
    ["미래정보", "예측한 날까지 자른 자료로 입력을 다시 만들어 비교. 한국·미국 모두 다른 칸 0개"],
    ["가격 검사", "한국에서 하루 가격제한폭을 넘는 수익률 0건"],
    ["코스피 급등일", "2026-07-31의 +17.9%를 종목 시세로 확인. 삼성전자 +26.8%, SK하이닉스 +30.0%, 시가총액 가중 +20.5%로 실제 급등이 맞다"]], widths=[2.8, 14.2], size=8.5)
P("고쳐서 다시 계산한 것", bold=True)
B("변동성에 반비례해 비중을 줄 때 종목과 비중이 한 칸씩 어긋나는 오류가 있었다. 고친 뒤의 값만 썼다.")

# ------------------------------------------------------------ 5
H("5. 결과")
H("5-1. 차트 그림 CNN: 이익이 비용보다 작다", 2)
IMG(CH / "v2_3_weekly.png", 16.0, "그림 3. 차트 그림으로 다음 5일을 예측한 결과")
B("한국은 순위가 높을수록 다음 주 수익이 좋았다. 가장 낮은 묶음은 연 \u221211.3%, 가장 높은 묶음은 연 +7.0%다. 나쁜 종목을 가리는 힘이 더 크다.")
B("그러나 매주 종목이 크게 바뀌어 1년에 44번 전부 갈아타는 셈이다. 비용을 빼면 상위 10% 매수가 연 \u22128.9%다.")
B("미국은 비용 전에도 순서가 없었다. 두 시드의 예측 순위가 0.12만큼만 닮아, 잡음을 배운 것이다.")
B("한 달 뒤를 맞히도록 바꿔 다시 학습하면(보완 1) 순위 상관이 0.027에서 0.041로 올랐다. 그래도 매수 성과는 2013년 뒤로 동일가중과 같았다.")

H("5-2. 지표 격자 CNN과 LSTM 순위: 날짜를 섞어도 같다", 2, newpage=True)
IMG(CH / "v2_5_shuffle.png", 16.0, "그림 4. 한국의 월말 순위 상관 (주황은 날짜 순서를 뒤섞어 다시 학습한 것)")
B("모든 표본의 날짜 순서를 똑같이 뒤섞어 다시 학습했다(보완 1). 흐름의 모양을 읽는다면 크게 나빠져야 하는데 0.076 → 0.077, 0.081 → 0.077로 거의 그대로다.")
B("60일 자료를 평균과 표준편차 28개로 줄여 선형 모형에 넣어도 LSTM과 같은 0.081이다.")
T(["한국, 상위 10% 매수, 비용 뒤", "연수익", "최대 낙폭", "알파 (t)", "2012년까지 t", "2013년부터 t"], [
    [n, f1(d.loc[("KR", k, 1.0), "연수익(CAGR)"]), f1(d.loc[("KR", k, 1.0), "최대낙폭"]), at(d, ("KR", k, 1.0)), f2(d.loc[("KR", k, 1.0), "앞 동일가중 대비 t"]), f2(d.loc[("KR", k, 1.0), "뒤 동일가중 대비 t"])]
    for n, d, k in (("지표 격자 CNN", IGS, "base 상위10+버퍼"), ("LSTM 순위", LSS, "base 상위10+버퍼"), ("요약값 선형 모형", LSS, "logitseq 상위10+버퍼"), ("20일 저변동", LSS, "lowvol 상위10+버퍼"), ("LightGBM (참고)", LSS, "lgbm 상위10+버퍼"))], widths=[5.0, 2.0, 2.2, 3.0, 2.4, 2.4], size=8.5)
B("상위 10%만 사면 두 신경망 모두 알파가 뚜렷하지 않다.")
B("LightGBM에 신경망의 순위를 반씩 섞으면(보완 2) 알파가 +12.6%에서 지표 격자 CNN +7.8%, LSTM +7.5%로 줄었다. 새로 보태는 것이 없다.")

H("5-3. 신경망이 실제로 본 것", 2, newpage=True)
IMG(CH / "v2_4_saw.png", 16.0, "그림 5. 신경망의 순위를 지표로 풀어 본 무게 (한국, 큰 것 일곱 개)")
B("예측 순위를 마지막 날 지표 15개로 풀면 지표 격자 CNN은 67%, LSTM은 70%가 설명된다.")
B("두 모델 모두 20일 변동성이 낮은 종목에 가장 큰 무게를 줬다. 지표 격자 CNN은 200일선보다 위에 있는 종목도 좋게 봤다.")
B("변동성 순위의 영향을 빼고 다시 고르면 하위 10% 제외의 알파는 둘 다 연 +0.4%(t값 1.30, 1.35)만 남는다.")

H("5-4. 저변동과 짝지어 비교 (추가 점검)", 2, newpage=True)
P("다섯 모델의 저장된 예측을 같은 규칙으로 다시 돌려, 같은 달의 저변동 수익과 하나씩 빼 비교했다.")
MM = ["20일 저변동", "그림 CNN", "지표 CNN", "지표 CNN 날짜섞음", "LSTM", "LSTM 날짜섞음", "LSTM 변동성", "로지스틱 15", "로지스틱 225", "다층 신경망", "요약값 로지스틱", "LightGBM"]
MN = ["20일 저변동", "차트 그림 CNN (21일)", "지표 격자 CNN", "지표 격자 CNN, 날짜 섞음", "LSTM 순위", "LSTM 순위, 날짜 섞음", "LSTM 변동성", "선형, 지표 15개", "선형, 격자 225칸", "단순 신경망, 격자 225칸", "선형, 요약값 28개", "LightGBM (참고)"]
c2 = lambda k, m_: f"{sg(A.loc[(k, m_), '동일가중 대비 연'])} ({f2(A.loc[(k, m_), '동일가중 대비 t'])})"
c3 = lambda k, m_: "기준" if m_ == "20일 저변동" else f"{sg(A.loc[(k, m_), '저변동 대비 연'])} ({f2(A.loc[(k, m_), '저변동 대비 t'])})"
T(["하위 10% 제외, 비용 뒤", "한국 초과 (t)", "한국\n저변동과 차이 (t)", "미국 초과 (t)", "미국\n저변동과 차이 (t)"], [[n, c2("KR", k), c3("KR", k), c2("US", k), c3("US", k)] for k, n in zip(MM, MN)], widths=[5.0, 3.0, 3.0, 3.0, 3.0], size=8.5, hl=[0])
B("한국에서 신경망과 저변동의 차이는 연 \u22121.5~+0.3%p다. 저변동보다 뚜렷하게 나은 신경망은 없고, 차트 그림 CNN은 뚜렷하게 나쁘다(t값 \u22124.50).")
B("미국에서도 저변동과의 차이가 모두 0에 가깝다. 지표 격자 CNN의 초과(+0.4%)도 t값 1.78로 부족하다.")
B("저변동을 이긴 것은 LightGBM뿐이다. 이 모델은 시장 국면과 베타, 시가총액 같은 자료를 더 넣었다. 모델의 복잡함보다 넣는 자료가 중요했다.")

H("5-5. LSTM 변동성: 더 정확해도 수익은 그대로", 2, newpage=True)
IMG(CH / "v2_6_vol.png", 16.0, "그림 6. 변동성 예측의 정확도와 수익 (한국)")
T(["비용 뒤", "연수익", "최대 낙폭", "전략 변동성", "알파 (t)"], [
    [n, f1(LVS.loc[(k, s, 1.0), "연수익(CAGR)"]), f1(LVS.loc[(k, s, 1.0), "최대낙폭"]), f1(LVS.loc[(k, s, 1.0), "변동성"]), at(LVS, (k, s, 1.0))]
    for n, k, s in (("한국, 저변동 30%, LSTM", "KR", "base 저변동30"), ("한국, 저변동 30%, 과거 60일", "KR", "hv60 저변동30"), ("한국, 고변동 10% 제외, LSTM", "KR", "base 고변동10 제외"), ("한국, 고변동 10% 제외, 과거 60일", "KR", "hv60 고변동10 제외"), ("미국, 저변동 30%, LSTM", "US", "base 저변동30"), ("미국, 저변동 30%, 과거 60일", "US", "hv60 저변동30"))], widths=[6.6, 2.4, 2.4, 2.6, 3.0], size=8.5)
B("다음 달 변동성 순위는 LSTM이 0.68로 가장 잘 맞혔다. 과거 60일 변동성을 그대로 쓰면 0.65다.")
B("LSTM이 과거 변동성보다 더 아는 부분만 떼어도 실제 변동성과 0.27만큼 닮았다. 그러나 그것으로 종목을 고르면 한국에서 손해였다.")
B("덜 흔들릴 종목을 아는 것과 더 오를 종목을 아는 것은 다르다. 보상은 꾸준히 조용했던 종목에 있고, 잠깐 조용해질 종목에는 없었다.")
B("미국 저변동 30%의 알파는 이미 알려진 저변동 효과를 빼면 연 \u22120.1%(t값 \u22120.16)로 사라진다.")

H("5-6. LSTM 시장 국면: 방향을 못 맞힌다", 2, newpage=True)
IMG(CH / "v2_7_regime.png", 15.5, "그림 7. 지수와 LSTM이 계산한 오를 확률 (시드 15개 평균)")
rg = lambda k, s: [f1(RG.loc[(k, s), "CAGR"]), f1(RG.loc[(k, s), "MDD"]), f2(RG.loc[(k, s), "샤프"]), f"{RG.loc[(k, s), '평균 비중']:.0%}"]
T(["비용 뒤, 샤프는 금리를 뺀 값", "연수익", "최대 낙폭", "샤프", "평균 비중"], [["한국, 보유"] + rg("KR", "보유"), ["한국, LSTM"] + rg("KR", "LSTM 15시드 이진"), ["한국, 200일선 \u00b12% 띠"] + rg("KR", "200일선 \u00b12% 띠"),
    ["미국, 보유"] + rg("US", "보유"), ["미국, LSTM"] + rg("US", "LSTM 15시드 이진"), ["미국, 200일선 \u00b12% 띠"] + rg("US", "200일선 \u00b12% 띠")], widths=[6.0, 2.6, 2.8, 2.6, 3.0], size=8.5)
B("확률이 거의 늘 0.5보다 높아 사실상 계속 보유한 것과 같다. '보통은 오른다'만 배웠다.")
B("오른 날과 내린 날을 가르는 힘(AUC)은 한국 0.44, 미국 0.48로 동전 던지기인 0.50보다 낮다.")
B("미국의 연수익이 보유보다 조금 높은 것은 2008년에 58일 동안 현금으로 빠진 덕분이다.")

H("5-7. 실험에서 나온 부산물 다시 보기 (추가 점검)", 2, newpage=True)
IMG(CH / "v2_8_band.png", 14.0, "그림 8. 200일선 \u00b12% 띠를 여섯 나라 지수에 적용 (배당과 현금 이자 없음)")
B("지수가 200일 평균보다 2% 넘게 높아지면 사고, 2% 넘게 낮아지면 파는 규칙이다. 미국 1971년부터, 한국 1997년부터 등 자료가 있는 전체 기간을 썼다.")
B("최대 낙폭은 여섯 나라 모두 줄었다. 샤프는 다섯 나라에서 높았지만 2008년을 빼면 독일, 홍콩, 한국 세 곳만 남고 미국은 0.62 대 0.60으로 뒤집힌다.")
IMG(CH / "v2_9_even.png", 14.0, "그림 9. 거래대금이 고른 종목 (한국)")
B("거래대금 고름은 60일 평균 거래대금을 60일 최대로 나눈 값이다. 갑자기 거래가 몰린 날이 없으면 높다. 변동성과 최근 수익 등을 함께 넣어도 창 길이 20~250일 모두 t값이 4를 넘는다.")
B(f"그런데 LightGBM이나 저변동에 더하면 성과가 떨어졌다. LightGBM 상위 10%에 25%만 섞어도 연 {sg(AD.loc['LightGBM + 고름 25% 상위10', '원래 모델 대비 연'])}p(t값 {f2(AD.loc['LightGBM + 고름 25% 상위10', '원래 모델 대비 t'])})다.")
H("신경망을 다섯 항으로 옮긴 수식", 3)
g5 = lambda k: [f1(G5.loc[(k, "마지막"), "연수익"]), f1(G5.loc[(k, "마지막"), "낙폭"]), f"{sg(G5.loc[(k, '마지막'), '동일가중 대비 연'])} ({f2(G5.loc[(k, '마지막'), 't'])})", f"{sg(G5.loc[(k, '마지막'), '2013~ 연'])} ({f2(G5.loc[(k, '마지막'), '2013~ t'])})"]
T(["한국, 상위 10% 매수, 비용 뒤", "연수익", "최대 낙폭", "초과 (t)", "2013년부터 초과 (t)"], [["다섯 항 수식"] + g5("5항 수식"), ["저변동 + 200일선보다 높은 정도"] + g5("저변동 + 200일선 이격")], widths=[6.0, 2.4, 2.6, 2.8, 3.2], size=8.5)
B("지표 격자 CNN을 다섯 지표로 흉내 낸 수식이다. 알파로는 +5.1%(t값 2.51)였지만 초과로는 t값 1.37이고, 앞의 두 항만 같은 무게로 더한 쪽이 더 낫다.")

# ------------------------------------------------------------ 6
H("6. 성과 해석")
H("6-1. 예측과 맞춰 보기", 2)
T(["예측", "결과", "맞았나"], [
    ["1. 비용이 주간 이익을 가져간다", "이익이 0이 되는 비용 0.09%, 실제 0.25%", "맞음"],
    ["2. 대부분 저변동이다", "순위 상관이 지표 격자 CNN 0.73, LSTM 0.76. 저변동을 빼면 +0.4%만 남음", "맞음"],
    ["3. 나쁜 종목 피하기에 몰린다", "하위 10% 제외는 t값 3.8~5.2, 상위 10% 매수는 알파의 t값 0.3~1.5", "맞음"],
    ["4. 미국에서 약하다", "모든 신경망이 저변동과 차이 없음", "맞음"],
    ["5. 시드에 흔들린다", "차트 그림 CNN은 흔들리고 LSTM은 거의 같음", "절반"],
    ["6. 정확해도 수익은 그대로", "정확도 0.65 → 0.68, 알파 +2.4% → +1.7%", "맞음"],
    ["7. 국면은 200일선보다 못하다", "AUC 0.44, 0.48. 200일선도 2020년 반등에서 보유 65.5% 대비 24.7%", "맞음"]], widths=[5.2, 9.8, 2.0], size=8.5)
H("6-2. 왜 모두 저변동으로 모였나", 2)
B("종목의 다음 달 수익은 거의 예측되지 않는다. 신경망은 틀린 정도를 줄이는 쪽으로 배우므로, 가장 오래가고 뚜렷한 성질 하나를 붙잡는다. 한국에서는 그것이 변동성이었다.")
B("지표 격자 CNN의 상위에서 하위를 뺀 수익은 저변동 요인에 1.04만큼, LSTM은 1.32만큼 함께 움직인다. 저변동에 투자한 것과 거의 같다.")
B("변동성은 한 번 높으면 오래 높다. 그래서 LSTM 변동성 모델만 예측에 성공했다. 지수의 방향에는 그런 성질이 약하고, 서로 겹치지 않는 자료가 1년에 12개뿐이다.")
H("6-3. 쓸 수 있는 조건", 2)
B("종목 고르기에는 신경망 대신 과거 변동성을 쓴다. 고변동 10%를 빼는 것이 가장 간단하고 결과도 같다.")
B("LSTM 변동성 예측은 위험을 재는 용도로는 쓸 여지가 있다. 과거 변동성보다 조금 더 정확하고 시드에 흔들리지 않는다.")
B("새 신경망을 시험할 때는 날짜 섞기와 저변동 짝 비교를 먼저 돌린다. 이 두 가지로 대부분 걸러진다.")

# ------------------------------------------------------------ 7
H("7. 강건성")
kk = [("20일 저변동", IGS, "lowvol 하위10 제외"), ("차트 그림 CNN", CCS, None), ("지표 격자 CNN", IGS, "base 하위10 제외"), ("LSTM 순위", LSS, "base 하위10 제외"), ("LSTM 변동성", LVS, "base 고변동10 제외")]
cck = [i for i in IGS.index if i[1] == "cc21 하위10 제외"][0][1]
T(["한국, 하위 10% 제외 알파", "전체 (t)", "2012년까지 t", "2013년부터 t", "비용 두 배 (t)"], [
    [n, at(d if s else IGS, ("KR", s or cck, 1.0)), f2((d if s else IGS).loc[("KR", s or cck, 1.0), "앞 동일가중 대비 t"]), f2((d if s else IGS).loc[("KR", s or cck, 1.0), "뒤 동일가중 대비 t"]), at(d if s else IGS, ("KR", s or cck, 2.0))] for n, d, s in kk], widths=[5.0, 3.2, 2.8, 2.8, 3.2], size=8.5, hl=[0])
T(["한국 초과 (t), 교체하는 주", "첫째 주", "둘째 주", "셋째 주", "넷째 주"], [[NM[k]] + [f"{sg(BW.loc[('KR', k, w), '동일가중 대비 연'])} ({f2(BW.loc[('KR', k, w), 't'])})" for w in (1, 2, 3, 4)] for k in ("20일 저변동", "그림 CNN", "지표 CNN", "LSTM")], widths=[5.0, 3.0, 3.0, 3.0, 3.0], size=8.5)
B("교체하는 주를 바꿔도 순서가 같다. 지표 격자 CNN이 저변동보다 0.1~0.5%p 높지만 차이는 작다.")
B("모든 모델이 2013년 뒤로 약해졌다.")
T(["시드를 바꿨을 때 (한국)", "예측 순위가 닮은 정도", "성과 변화"], [
    ["차트 그림 CNN (5일)", "0.45", "상위\u2212하위 월 +1.39% → +0.88% (비용 전)"],
    ["지표 격자 CNN", "0.87", "하위 10% 제외 t값 5.89 → 5.63, 상위 10% 매수 1.50 → 2.71"],
    ["LSTM 순위", "0.99", "하위 10% 제외 t값 4.35 → 4.37"],
    ["LSTM 변동성", "0.998", "고변동 10% 제외 t값 3.78 → 3.96"]], widths=[4.6, 4.2, 8.2], size=8.5)
B("상위 10%만 사는 결과는 시드에 따라 결론이 바뀐다. 시드 하나로 판단하면 안 된다.")

H("7-1. 연도별 수익률", 2, newpage=True)
yy = list(range(2005, 2027))
g = lambda d, c: d[c].reindex(yy)
YY = pd.DataFrame({"동일가중": g(YL, "KR 동일가중"), "20일\n저변동": g(YL, "KR lowvol 하위10 제외"), "차트 그림\nCNN": g(YC, "KR 21일모델 하위10 제외 월간"), "지표 격자\nCNN": g(YG, "KR base 하위10 제외"), "LSTM\n순위": g(YL, "KR base 하위10 제외"), "LSTM\n변동성": g(YV, "KR base 고변동10 제외")})
YY.loc[2005, "차트 그림\nCNN"] = float("nan")
T(["한국"] + list(YY.columns), [[f"{y}*" if y in (2005, 2026) else str(y)] + ["" if pd.isna(v) else sg(v) for v in YY.loc[y]] for y in yy], widths=[2.0] + [2.5] * 6, size=8)
P("* 2005년은 2월부터, 2026년은 10월까지다. 차트 그림 CNN의 2005년은 시작일이 달라 비웠다.")
nn = {c: int((YY[c].iloc[1:] > YY["동일가중"].iloc[1:]).sum()) for c in YY.columns[1:]}
B("2006년부터 21년 중 동일가중을 이긴 해: " + ", ".join(f"{c.replace(chr(10), ' ')} {v}년" for c, v in nn.items()) + ".")

# ------------------------------------------------------------ 8
H("8. 한계")
B("미국 자료는 지금 상장된 종목 위주라 수익 수준이 실제보다 높게 나온다. 신호가 약하다는 결론은 그대로다.")
B("계산 시간 때문에 작은 신경망을 3년마다 한 번 학습했고, 한 번에 표본 15만 개까지만 썼다. 더 큰 모델은 다를 수 있다.")
B("한국 상위 500, 미국 상위 1,000 종목만 봤다. 소형주에서는 단기 정보가 더 클 수 있지만 비용도 커진다.")
B("가격과 거래대금만 넣었다. 재무나 뉴스를 넣은 신경망의 결과는 이 보고서로 알 수 없다.")
B("여섯 나라 지수 점검은 배당과 현금 이자를 넣지 않았다. 배당은 보유에, 이자는 200일선 규칙에 유리하다.")

# ------------------------------------------------------------ 9
H("9. 결론")
P("가격과 거래대금만 넣은 신경망 다섯 개는 새로운 신호를 찾지 못했다. 종목 순위 모델은 저변동을 다시 찾아냈고, 국면 모델은 아무것도 찾지 못했다. 모두 효과 없음으로 판정한다.")
T(["구분", "내용"], [
    ["판정", "신경망 다섯 모델: 효과 없음\n거래대금 고름, 200일선 \u00b12% 띠: 보조\n다섯 항 수식: 두 항 규칙보다 못해 쓰지 않음"],
    ["최종 성과 (한국, 비용 뒤)", "\n".join(f"{NM[k]} {f1(A.loc[('KR', k), '연수익'])}, 낙폭 {f1(A.loc[('KR', k), '낙폭'])}, 초과 {sg(A.loc[('KR', k), '동일가중 대비 연'])}" for k in NM)],
    ["남길 사실 1", "날짜를 섞어도 성과가 같으면 신경망은 흐름을 읽은 것이 아니다"],
    ["남길 사실 2", "변동성을 더 정확히 맞히는 것과 수익을 내는 것은 다른 문제다"],
    ["남길 사실 3", "혼자서 t값 4를 넘는 신호도 이미 있는 규칙에 더하면 해가 될 수 있다"],
    ["다음 확인거리", "저변동에 200일선보다 높은 정도를 더한 두 항 규칙이 다른 시장에서도 통하는지"]], widths=[4.2, 12.8], size=8.5)
H("9-1. 다시 돌리기", 2)
P("신경망 학습 코드와 순서는 deep_learning_five/dl_candle_cnn, deep_learning_five/dl_indicator_grid, deep_learning_five/lstm_rank, deep_learning_five/lstm_vol, deep_learning_five/lstm_regime 폴더의 결과기록에 있다. 이 보고서의 점검은 deep_learning_five 폴더에서 checks.py를 A KR, A US, B KR, B US, D, E, F, G 인자로 한 번씩 실행하고 v2_charts.py, build_report.py를 차례로 실행한다.")

doc.save(OUT)
print("저장:", OUT)
sys.path.insert(0, os.environ.get("JOBKIT_HOME", "jobkit_home"))
from jobkit.common import to_pdf  # noqa: E402
print("PDF:", to_pdf(OUT))
