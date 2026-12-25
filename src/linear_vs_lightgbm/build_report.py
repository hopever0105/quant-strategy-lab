# -*- coding: utf-8 -*-
"""B-33 선형회귀 vs LightGBM 보고서. 숫자는 results/ 와 결과기록에서만. 추가 점검 checks.py, 그림 v2_charts.py.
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
AK, AU = (rd(f"8_A_단계별_{n}.csv").set_index("모델") for n in ("KR", "US"))
BK, BU = (rd(f"8_B_짝비교_{n}.csv").set_index("구간") for n in ("KR", "US"))
CK, CU = rd("8_C_무작위_KR.csv"), rd("8_C_무작위_US.csv"); SZ = rd("8_F_크기별.csv").set_index(["모델", "구간"])
GK, GU = (rd(f"8_G_큰상승제외_{n}.csv").set_index(["모델", "지운 기준"]) for n in ("KR", "US"))
F4 = rd("4_최종.csv").set_index(["시장", "설정"]); YR = rd("4_연도별.csv"); DS = rd("5_깎은샤프.csv").set_index(["시장", "설정"]); RG = rd("6_요인회귀.csv").set_index(["시장", "설정"]); SG = rd("6_강건성.csv").set_index(["시장", "설정", "구간"])
DK, DU = (pd.read_pickle(HERE / "work" / f"chk_daily_{n}.pkl").fillna(0) for n in ("KR", "US"))
LI, LG_, L, T_ = "선형 최종", "LightGBM 시장특징+시드3", "선형 × 국면 (선형 최종)", "LightGBM 최종"
cg = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
dd = lambda r: ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()
ex = lambda r: f"{sg(r['초과 연'])} ({f2(r['초과 t'])})"

# ------------------------------------------------------------ 표지
H("선형회귀와 LightGBM, 종목 고르기 대결", 1, newpage=False)
P("같은 자료를 주고 다음 달 오를 종목을 고르게 했을 때, 복잡한 모델이 왜 이기고 언제 이기지 못하는가")
P("검증 기간: 2005-01 ~ 2026-10 (한국 시가총액 상위 500, 상장폐지 포함 / 미국 거래대금 상위 1,000)  |  포트폴리오용 연구 자료이며 실제 매매가 아닙니다")
T(["시장", "결과"], [
    ["한국", "LightGBM이 크게 앞섭니다. 선형회귀는 후보 전체를 똑같이 산 것보다 조금 나은 정도라 보조로만 씁니다"],
    ["미국", "두 모델이 같습니다. 둘 다 후보 전체를 똑같이 산 것과 뚜렷하게 다르지 않습니다"]], widths=[2.6, 14.4], size=9.5)
T(["2005 ~ 2026, 비용 뒤", "연수익", "최대 낙폭", "샤프", "동일가중 대비\n연 초과 (t)"], [
    ["한국 LightGBM", f1(AK.loc[T_, "연수익"]), f1(AK.loc[T_, "낙폭"]), f2(AK.loc[T_, "샤프"]), ex(AK.loc[T_])],
    ["한국 선형회귀", f1(AK.loc[L, "연수익"]), f1(AK.loc[L, "낙폭"]), f2(AK.loc[L, "샤프"]), ex(AK.loc[L])],
    ["한국 동일가중 / 코스피", f"{f1(cg(DK['동일가중']))} / {f1(cg(DK['지수']))}", f"{f1(dd(DK['동일가중']))} / {f1(dd(DK['지수']))}", "", "기준"],
    ["미국 LightGBM", f1(AU.loc[T_, "연수익"]), f1(AU.loc[T_, "낙폭"]), f2(AU.loc[T_, "샤프"]), ex(AU.loc[T_])],
    ["미국 선형회귀", f1(AU.loc[L, "연수익"]), f1(AU.loc[L, "낙폭"]), f2(AU.loc[L, "샤프"]), ex(AU.loc[L])],
    ["미국 동일가중 / S&P 500 ETF", f"{f1(cg(DU['동일가중']))} / {f1(cg(DU['지수']))}", f"{f1(dd(DU['동일가중']))} / {f1(dd(DU['지수']))}", "", "기준"]], widths=[5.2, 3.2, 3.6, 1.6, 3.4], size=9, hl=[0])
P("핵심 세 가지", bold=True)
B("한국에서 차이를 만든 것은 '조합'입니다. 자료를 하나씩만 보게 막은 나무 모델은 선형회귀와 같은 수준으로 내려갑니다.")
B("'가장 많이 흔들리는 10%만 피하면 선형회귀로도 충분하다'는 생각은 틀렸습니다. 그 규칙을 넣어도 성과가 거의 그대로입니다.")
B(f"두 모델의 차이도 줄고 있습니다. 2021년 뒤에는 연 {sg(BK.loc['2021~2026', 'LightGBM - 선형 연'])}(t값 {f2(BK.loc['2021~2026', 'LightGBM - 선형 t'])})로 뚜렷하지 않습니다.")

# ------------------------------------------------------------ 1
H("1. 요약")
T(["질문", "결과"], [
    ["한국에서 누가 이기나", f"LightGBM. 달별 차이 연 {sg(BK.loc['전체', 'LightGBM - 선형 연'])}(t값 {f2(BK.loc['전체', 'LightGBM - 선형 t'])})"],
    ["미국에서는", f"차이 없음. 연 {sg(BU.loc['전체', 'LightGBM - 선형 연'])}(t값 {f2(BU.loc['전체', 'LightGBM - 선형 t'])})"],
    ["왜 이기나", "여러 자료와 시장 상태를 한꺼번에 조합해 보기 때문이다. 자료 하나의 굽은 모양은 그보다 작은 몫이다"],
    ["선형을 고쳐 따라잡을 수 있나", f"자료를 열 칸으로 나누고 시장 상태를 곱하면 초과가 {sg(AK.loc[L, '초과 연'])}에서 {sg(AK.loc['10분위 더미 × 국면', '초과 연'])}로 는다. 그래도 LightGBM의 절반이다"],
    ["무엇을 가장 많이 보나", "두 시장 모두 고유변동성. 시장과 상관없이 혼자 흔들리는 정도다"]], widths=[5.0, 12.0], size=8.5)
IMG(CH / "v2_1_nav.png", 16.0, "그림 1. 2005년에 1을 넣었을 때 누적 가치 (비용 뒤, 로그 눈금)")
P("동일가중은 후보 종목 전부를 같은 금액으로 산 것이다. 샤프는 수익에서 금리를 뺀 뒤 변동성으로 나눈 값이다.")

# ------------------------------------------------------------ 2
H("2. 가설")
P("선형회귀는 자료마다 점수를 하나씩 주고 더한다. 예를 들어 변동성이 한 단계 높아질 때마다 늘 같은 만큼 깎는다. 이해하기 쉽지만 '아주 많이 흔들리는 종목만 나쁘다'나 '작은 종목에서만 반등한다' 같은 모양은 그대로 담지 못한다.")
P("LightGBM은 '변동성이 이 값보다 큰가, 시장이 오르는 중인가' 같은 질문을 가지치듯 이어 가는 나무 수백 개를 더한 모델이다. 굽은 모양과 조합을 스스로 찾는다. 대신 우연히 생긴 모양까지 배울 위험이 크다.")
P("한국은 작은 종목과 크게 흔들리는 종목의 거래에 개인투자자가 많아 이런 모양이 뚜렷할 것으로 봤다. 손해를 보는 쪽은 급등을 기대하고 크게 흔들리는 종목을 비싸게 사는 투자자다.")
P("결과를 보기 전에 정한 예측", bold=True)
T(["번호", "예측", "확인한 곳"], [
    ["1", "한국에서는 LightGBM이 앞선다", "5-1, 5-4"],
    ["2", "미국에서는 둘 다 약하고 차이가 작다", "5-5"],
    ["3", "이기는 까닭은 굽은 모양이거나 조합이다", "5-3"],
    ["4", "2020년 뒤와 비용 두 배에서 약해진다", "5-4, 7"]], widths=[1.4, 12.2, 3.4], size=8.5)
P("예측은 기본 실행의 결과가 나오기 전에 정했지만, 문서로 적은 것은 기본 실행 직후다. 내용은 고치지 않았다.")

# ------------------------------------------------------------ 3
H("3. 전략 규칙")
T(["항목", "내용"], [
    ["후보", "한국은 시가총액 상위 500, 60일 평균 거래대금 1억 원 이상. 미국은 거래대금 상위 1,000, 주가 5달러 이상"],
    ["자료", "한국 18개, 미국 17개. 1주~12개월 수익, 변동성, 이동평균과의 거리, 거래대금, 베타, 고유변동성, 왜도, 52주 고점과의 거리, 시가총액(한국)"],
    ["맞힐 것", "다음 21거래일 수익의 순위"],
    ["선형회귀 최종", "자료를 순위로 바꾸고, 시장이 200일 평균 위인지 아래인지를 곱한 값을 더해 넣는다"],
    ["LightGBM 최종", "나무 300개. 시장 상태 3개를 함께 넣고, 시작값을 바꾼 세 모델의 답을 평균한다"],
    ["학습", "해마다 다시 학습한다. 그해가 시작되기 5거래일 전까지 결과가 나온 자료만 쓴다"],
    ["매매", "매달 말 예측 상위 10%를 같은 금액으로 산다. 한국은 상위 20% 밖으로 밀려날 때 판다. 미국은 매달 새로 고른다"],
    ["비용", "한 번 거래할 때 한국 0.25%, 미국 0.10%"],
    ["설정 고르기", "2005~2018년 샤프가 0.05 넘게 좋아질 때만 바꾼다. 2019년부터는 마지막에 한 번만 본다"]], widths=[3.2, 13.8], size=8.5)
P("표에 나오는 말", bold=True)
B("초과: 전략의 달 수익에서 동일가중의 달 수익을 뺀 평균(연으로 환산). 알파는 여기서 시장이 움직인 몫까지 뺀 값이다.")
B("t값: 우연일 가능성을 재는 숫자. 2를 넘으면 우연으로 보기 어렵다. 괄호 안에 적었다.")

# ------------------------------------------------------------ 4
H("4. 데이터와 검증")
T(["항목", "내용"], [
    ["한국", "2000-02 ~ 2026-10, 2,259종목(상장폐지 포함), 달마다 평균 499종목. 하루 가격제한폭을 넘은 수익률 0건"],
    ["미국", "2000-02 ~ 2026-11, 2,824종목. 하루에 50% 넘게 움직인 234건이 남아 있다. 지금 상장된 종목만 있어 수익 수준이 실제보다 높게 나온다"],
    ["엔진 점검", "코스피 보유 연 7.07%, S&P 500 ETF 보유 연 8.15%가 직접 계산과 일치. 1,000만 원 매수 비용 25,000원, 10,000원도 일치"],
    ["미래정보", "자료를 그날까지만 잘라 다시 만들어도 다른 값 0개. 학습과 검증 기간이 겹친 해 0개"]], widths=[2.8, 14.2], size=8.5)

# ------------------------------------------------------------ 5
H("5. 결과")
H("5-1. 기본과 보완 1~3", 2)
T(["시장", "모델", "바꾼 것", "2005~2018 샤프", "전체 샤프", "연수익", "채택"], [
    ["한국", "선형", "기본", "0.31", "0.31", "6.7%", "기준"],
    ["", "선형", "보완 1: 상위 20% 밖으로 나갈 때 팔기", "0.41", "0.41", "8.3%", "유지"],
    ["", "선형", "보완 2: 시장 상태를 곱해 넣기", "0.54", "0.43", "9.4%", "유지"],
    ["", "LightGBM", "기본", "0.48", "0.42", "9.5%", "기준"],
    ["", "LightGBM", "보완 1: 상위 20% 밖으로 나갈 때 팔기", "0.59", "0.56", "12.2%", "유지"],
    ["", "LightGBM", "보완 3: 시장 상태와 세 모델 평균", "0.97", "0.75", "18.5%", "유지"],
    ["미국", "선형", "기본", "0.38", "0.39", "8.3%", "기준"],
    ["", "선형", "보완 2: 시장 상태를 곱해 넣기", "0.44", "0.48", "11.7%", "유지"],
    ["", "LightGBM", "기본", "0.41", "0.40", "8.9%", "기준"],
    ["", "LightGBM", "보완 3: 시장 상태와 세 모델 평균", "0.46", "0.51", "12.4%", "유지"]], widths=[1.4, 2.2, 6.6, 2.2, 1.7, 1.6, 1.3], size=8.5, hl=[2, 5, 7, 9])
B("두 모델 모두 시장 상태를 넣었을 때 가장 크게 나아졌다.")
B("계수 줄이기, 제곱한 값 넣기, 상위 20% 사기, 최근 10년만 배우기, 나무 얕게 만들기는 기준을 넘지 못해 버렸다.")
B("두 모델의 순위를 반반 섞어도 한국은 LightGBM 하나보다 못했고, 미국은 거의 같았다.")

H("5-2. 두 모델이 보는 것", 2, newpage=True)
IMG(CH / "v2_4_imp.png", 15.0, "그림 2. 예측에 많이 쓰인 자료")
B("LightGBM은 두 시장 모두 고유변동성을 가장 많이 쓴다. 2010, 2015, 2020, 2025년까지 배운 네 모델에서 모두 1위였다.")
B("선형회귀는 거래대금에 크게 기댄다. 거래대금과 변동성이 겹치는 정보라서 한쪽에 몰아 준 것이다.")
IMG(CH / "v2_3_shape.png", 15.5, "그림 3. 자료 값에 따라 LightGBM이 순위를 올리고 내린 정도 (2025년까지 배운 모델)")
B("고유변동성은 직선이 아니다. 한국은 상위 10%에서 뚝 떨어지고, 미국은 상위 20%만 깎인다. 거래대금과 1년 상승률은 거의 직선이다.")
B("그래서 '상위 10%만 따로 빼면 선형회귀로 충분하지 않을까'라는 다음 질문이 나왔다. 결과기록에서는 답하지 못한 채 남긴 가설이다.")

H("5-3. 무엇이 차이를 만들었나 (추가 점검)", 2, newpage=True)
P("선형회귀에 재료를 하나씩 더하고, 나무 모델에서는 하나씩 빼서 어디에서 차이가 벌어지는지 봤다. 새 후보를 고르려는 시험이 아니다.")
IMG(CH / "v2_2_ladder.png", 16.0, "그림 4. 선형회귀에서 LightGBM까지 (파랑은 선형회귀, 주황·빨강은 나무 모델)")
d = lambda k: AK.loc[k]
T(["한국", "샤프", "2005~2018 샤프", "2019년부터 샤프", "초과 (t)", "LightGBM 최종과의\n차이 (t)"], [
    [n, f2(d(k)["샤프"]), f2(d(k)["학습샤프"]), f2(d(k)["검증샤프"]), ex(d(k)), "기준" if k == T_ else f"{sg(-d(k)['LightGBM - 이 모델 연'])} ({f2(-d(k)['차이 t'])})"] for n, k in (
        ("선형", "선형"), ("선형 최종 (시장 상태 곱함)", L), ("선형 최종에서 고유변동성 상위 10% 빼기", "선형 최종에서 고유변동성 상위 10% 빼기"), ("선형 최종에 고유변동성 상위 10% 표시 추가", "선형 × 국면 + 고유변동성 꼬리"), ("자료마다 열 칸으로 나누고 시장 상태 곱함", "10분위 더미 × 국면"), ("나무, 자료 하나씩만 봄", "트리, 교차 없음"), ("나무, 시장 상태 없음", "트리 (국면 정보 없음)"), ("LightGBM 최종", T_))], widths=[6.2, 1.5, 2.2, 2.2, 2.4, 2.7], size=8.5, hl=[7])
B(f"고유변동성 상위 10%를 빼도 선형 최종의 샤프는 {f2(d(L)['샤프'])}에서 {f2(d('선형 최종에서 고유변동성 상위 10% 빼기')['샤프'])}로 거의 그대로다. 선형회귀가 산 종목 가운데 그런 종목은 원래 0.1%도 안 됐다. 오히려 아주 조용한 종목만 사는 것이 약점이다.")
B(f"나무 모델이 자료를 하나씩만 보게 막으면 초과가 {sg(d('트리, 교차 없음')['초과 연'])}로 선형 수준이 된다. 여러 자료를 함께 보게 하면 {sg(d('트리 (국면 정보 없음)')['초과 연'])}, 시장 상태까지 함께 보게 하면 {sg(d(T_)['초과 연'])}다.")
B("자료마다 열 칸으로 나눠 굽은 모양을 넣어 주면 선형회귀도 나아지지만 격차의 3분의 1쯤만 메운다. 나머지는 조합의 몫이다. 자료를 둘씩 곱해 넣는 정도로는 이 조합을 따라가지 못했다.")
B("다만 2019년부터의 샤프는 열 칸으로 나눈 선형회귀(0.56)가 LightGBM 최종(0.41)보다 높다. LightGBM의 우위는 앞 기간에 몰려 있다.")

H("5-4. 언제 이겼나 (추가 점검)", 2, newpage=True)
IMG(CH / "v2_5_period.png", 15.5, "그림 5. 기간별 동일가중 대비 초과")
b = lambda t, k: [k, f"{int(t.loc[k, '달 수'])}"] + [f"{sg(t.loc[k, c + ' 연'])} ({f2(t.loc[k, c + ' t'])})" for c in ("선형 초과", "LightGBM 초과", "LightGBM - 선형")]
T(["한국", "달 수", "선형 초과 (t)", "LightGBM 초과 (t)", "두 모델의 차이 (t)"], [b(BK, k) for k in ("전체", "2009 제외", "2020 제외", "2005~2009 제외", "지수가 오른 달", "지수가 내린 달")], widths=[4.4, 1.8, 3.4, 3.8, 3.6], size=8.5)
B("2009년이나 2005~2009년을 통째로 빼도 LightGBM이 앞선다. 한 해 덕분이 아니다.")
B("선형회귀는 코스피가 내린 달에만 벌고 오른 달에는 진다. LightGBM은 둘 다 번다. 두 모델이 갈리는 곳은 오르는 장이다.")
B("다만 초과는 점점 작아졌다. 2016년 뒤로는 LightGBM도 t값 2에 못 미친다.")
IMG(CH / "v2_7_size.png", 15.0, "그림 6. 종목 크기로 나눠 그 안에서 고를 때 (한국)")
B("LightGBM은 큰 종목 안에서도, 작은 종목 안에서도 고른다. 선형회귀는 거래대금이 큰 절반에서만 뚜렷하다.")

H("5-5. 미국: 두 모델이 같다", 2, newpage=True)
v = lambda k: AU.loc[k]
T(["미국", "연수익", "최대 낙폭", "샤프", "초과 (t)"], [
    [n, f1(v(k)["연수익"]), f1(v(k)["낙폭"]), f2(v(k)["샤프"]), ex(v(k))] for n, k in (("선형", "선형"), ("선형 최종", L), ("선형 최종에서 고유변동성 상위 10% 빼기", "선형 최종에서 고유변동성 상위 10% 빼기"), ("자료마다 열 칸으로 나누고 시장 상태 곱함", "10분위 더미 × 국면"), ("나무, 자료 하나씩만 봄", "트리, 교차 없음"), ("나무, 시장 상태 없음", "트리 (국면 정보 없음)"), ("LightGBM 최종", T_))], widths=[7.0, 2.3, 2.5, 1.8, 3.4], size=8.5, hl=[6])
B("어떤 방법도 동일가중을 뚜렷하게 넘지 못했다(t값 2 미만).")
B("2020년 한 해에 LightGBM은 52.4%, 선형회귀는 1.1%였다. 이 해를 빼면 선형회귀가 오히려 조금 낫다. 두 모델의 순서는 운에 가깝다.")
B("미국 LightGBM이 중요하게 본 자료는 고유변동성 말고는 배울 때마다 순위가 바뀌었다. 신호가 약하다는 뜻이다.")

# ------------------------------------------------------------ 6
H("6. 성과 해석")
H("6-1. 예측과 맞춰 보기", 2)
T(["예측", "결과", "맞았나"], [
    ["1. 한국은 LightGBM", f"차이 연 {sg(BK.loc['전체', 'LightGBM - 선형 연'])}(t값 {f2(BK.loc['전체', 'LightGBM - 선형 t'])})", "맞음"],
    ["2. 미국은 둘 다 약함", f"초과 t값 {f2(AU.loc[L, '초과 t'])}, {f2(AU.loc[T_, '초과 t'])}", "맞음"],
    ["3. 굽은 모양이거나 조합", "조합. 굽은 모양은 분명히 있지만 성과에 준 몫은 작다", "절반"],
    ["4. 2020년 뒤와 비용에 약함", "2016년 뒤 약해짐. 비용 두 배에서는 연 15.4%로 버팀", "절반"]], widths=[4.8, 10.2, 2.0], size=8.5)
H("6-2. 어디서 벌었나 (한국)", 2)
r1, r2 = RG.loc[("KR", LI)], RG.loc[("KR", LG_)]
T(["잘 알려진 요인을 뺀 결과", "남는 수익 (t)", "시장", "작은 종목", "모멘텀", "단기 반전", "저변동"], [[n] + [f"{sg(r['알파(연)'])} ({f2(r['알파t'])})"] + [m(f"{r[c]:+.2f}") for c in ("Mkt-RF", "SMB", "MOM", "STR", "LVOL")] for n, r in (("선형 최종", r1), ("LightGBM 최종", r2))], widths=[4.4, 3.2, 1.8, 2.0, 1.8, 2.0, 1.8], size=8.5)
B("선형회귀의 수익은 작은 종목과 단기 반전 쪽으로 기운 것으로 거의 설명된다. LightGBM은 이것을 빼고도 남는다.")
g = lambda t, k, c: f"{sg(t.loc[(k, c), '초과 연(비용 전)'])} ({f2(t.loc[(k, c), 't'])})"
T(["21일에 크게 오른 종목을 전략과\n후보에서 똑같이 지우면 (비용 전 초과)", "지우지 않음", "50% 넘게 오른 것", "25% 넘게 오른 것"], [[f"{n} {k}"] + [g(t, k, c) for c in (99, .5, .25)] for n, t in (("한국", GK), ("미국", GU)) for k in ("선형", "LightGBM")], widths=[6.4, 3.4, 3.6, 3.6], size=8.5)
B("한국의 두 모델은 크게 오른 몇 종목에 기대지 않는다. 이런 종목은 후보 전체에 더 많아서, 똑같이 지우면 초과가 오히려 커진다. 미국은 지울수록 줄어든다.")
H("6-3. 쓸 수 있는 조건", 2)
B("한국 월간 종목 고르기에는 LightGBM을 쓴다. 규칙을 한눈에 볼 수 있어야 한다면 '열 칸으로 나누고 시장 상태를 곱한 선형회귀'가 차선이다.")
B("미국은 어느 쪽도 쓰지 않는다. 지수를 사는 편이 낫다.")
B("한국 LightGBM도 최근 10년의 힘은 약하다. 앞선 10년의 숫자를 기대하면 안 된다.")

# ------------------------------------------------------------ 7
H("7. 강건성")
f = lambda n, k: F4.loc[(n, k)]
T(["", "비용 두 배\n연수익", "2005~2018\n샤프", "2019년부터\n샤프", "2019년부터\n알파 (t)", "시도 횟수로\n깎은 샤프", "동일가중을\n이긴 해"], [
    [f"{NMS} {t}", f1(f(n, k)["비용2배연"]), f2(f(n, k)["학습샤프"]), f2(f(n, k)["검증샤프"]), f"{sg(f(n, k)['검증EW대비'])} ({f2(f(n, k)['검증EW대비t'])})", f2(DS.loc[(n, k), "깎은샤프"]), str(f(n, k)["EW이긴해"])] for n, NMS in (("KR", "한국"), ("US", "미국")) for t, k in (("선형", LI), ("LightGBM", LG_))], widths=[3.6, 2.1, 2.2, 2.2, 2.9, 2.1, 1.9], size=8.5)
IMG(CH / "v2_6_random.png", 15.0, "그림 7. 사고파는 횟수를 비슷하게 맞춘 무작위 순위와 비교")
B(f"한국 무작위 100번의 알파 t값은 평균 {f2(CK['t'].mean())}, 최고 {f2(CK['t'].max())}다. 선형은 {f2(AK.loc[L, '알파 t'])}, LightGBM은 {f2(AK.loc[T_, '알파 t'])}다. 선형은 무작위 중 가장 운이 좋았던 것과 비슷해서 보조로만 둔다.")
B(f"미국 무작위는 평균 {f2(CU['t'].mean())}, 최고 {f2(CU['t'].max())}다. 두 모델은 무작위보다는 낫지만 동일가중을 뚜렷하게 넘지는 못했다.")
s = lambda n, k, z: f"{sg(SG.loc[(n, k, z), '초과'])} ({f2(SG.loc[(n, k, z), 't'])})"
T(["알파 (t)", "지수가\n200일선 위", "지수가\n200일선 아래", "2005~2015", "2016년부터", "2025년 제외"], [[f"{NMS} {t}"] + [s(n, k, z) for z in ("200일선 위", "200일선 아래", "앞 2005~2015", "뒤 2016~", "2025 제외")] for n, NMS in (("KR", "한국"), ("US", "미국")) for t, k in (("선형", LI), ("LightGBM", LG_))], widths=[3.2, 2.8, 2.8, 2.8, 2.7, 2.7], size=8.5)
H("7-1. 연도별 수익률", 2, newpage=True)
IMG(CH / "v2_8_years.png", 14.5, "그림 8. 동일가중보다 더 번 수익")
Y = YR.pivot(index="연도", columns=["시장", "설정"], values="수익"); E_ = YR.groupby(["연도", "시장"])["동일가중"].first().unstack()
T(["연도", "한국\n선형", "한국\nLightGBM", "한국\n동일가중", "미국\n선형", "미국\nLightGBM", "미국\n동일가중"], [
    [f"{y}*" if y in (2005, 2026) else str(y)] + [sg(x) for n in ("KR", "US") for x in (r[(n, LI)], r[(n, LG_)], E_.loc[y, n])] for y, r in Y.iterrows()], widths=[2.0] + [2.5] * 6, size=7.5)
P("* 2005년은 2월부터, 2026년은 한국 10월·미국 11월까지다.")

# ------------------------------------------------------------ 8
H("8. 한계")
B("한국 LightGBM의 설정은 앞선 연구에서 전체 기간을 보고 고른 것이다. 2019년 뒤의 숫자도 완전히 새 자료에서 나온 것이 아니라 실제보다 좋을 수 있다.")
B("그래서 두 모델의 비교도 LightGBM에 조금 유리하다. 다만 설정을 고르기 전의 기본 LightGBM도 선형보다 나았다.")
B("LightGBM의 시장 상태는 세 가지이고 세 모델을 평균했다. 선형은 한 가지에 모델 하나다. 5-3의 마지막 단계에는 이 차이도 섞여 있다.")
B("자료 값과 영향의 모양(그림 3)은 2025년까지 배운 모델 하나를 2026년 열 달에 대 본 것이다.")
B("시장마다 13가지를 시험했다. 같은 자료로 한 앞선 연구까지 세면 더 많다. 깎은 샤프는 13가지만 반영했다.")
B("미국 자료에는 상장폐지 종목이 없다. 큰돈이 들어갈 때 가격이 밀리는 비용은 두 시장 모두 넣지 않았다.")

# ------------------------------------------------------------ 9
H("9. 결론")
P("한국에서 LightGBM이 선형회귀를 이긴 까닭은 자료와 시장 상태를 함께 보고 조합했기 때문이다. 자료 하나의 특별한 모양을 규칙으로 옮겨서는 대신할 수 없었다. 미국에서는 복잡한 모델을 쓸 이유가 없었다.")
T(["구분", "내용"], [
    ["판정", "한국 선형회귀: 보조\n한국 LightGBM: 이 비교에서 우세 (전략 판정은 앞선 연구에서 이미 '쓸 만함')\n미국: 두 모델 모두 효과 없음"],
    ["최종 성과", f"한국 LightGBM 연 {f1(AK.loc[T_, '연수익'])}, 최대 낙폭 {f1(AK.loc[T_, '낙폭'])}, 샤프 {f2(AK.loc[T_, '샤프'])}\n한국 선형 연 {f1(AK.loc[L, '연수익'])}, 최대 낙폭 {f1(AK.loc[L, '낙폭'])}, 샤프 {f2(AK.loc[L, '샤프'])}"],
    ["남길 사실 1", "나무 모델의 힘은 자료 하나의 굽은 모양보다 조합에서 더 많이 나온다. 그중에서도 시장 상태와의 조합이 가장 크다"],
    ["남길 사실 2", "고유변동성 상위 10%를 빼는 규칙은 선형회귀를 LightGBM으로 바꿔 주지 못한다"],
    ["다음 확인거리", "LightGBM이 자주 쓰는 조합 몇 개만 뽑아 선형회귀에 넣으면 어디까지 따라잡는지 본다"]], widths=[3.2, 13.8], size=8.5)
H("9-1. 다시 돌리기", 2)
P("linear_vs_lightgbm 폴더에서 step0_check.py부터 step7_extra.py까지 차례로 실행한다. 이어서 checks.py를 A, B, G, I(각각 KR, US), F KR, C KR 100 .93, C US 100 .85 인자로 실행하고 v2_charts.py, build_report.py를 실행한다. ml_tree_rank와 mlp_cross_section 폴더의 코드와 예측 파일이 필요하다.")

doc.save(OUT)
print("저장:", OUT)
sys.path.insert(0, os.environ.get("JOBKIT_HOME", "jobkit_home"))
from jobkit.common import to_pdf  # noqa: E402
print("PDF:", to_pdf(OUT))
