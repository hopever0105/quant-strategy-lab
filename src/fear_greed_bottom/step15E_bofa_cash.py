# -*- coding: utf-8 -*-
"""추가 검증 E: BofA 펀드매니저 설문 현금비중 '5% 이상' 사례 이후 S&P500 수익 (공개 보도로 확인된 점만)

- 2026-11-23 웹 검색으로 확인한 보도만 쓴다. 숫자가 기사에 없으면 값을 만들지 않고 '수치 미확인'으로 둔다.
- 기준일 = 보도일(설문 발표일). 다음 거래일 종가 진입, 3·6·12개월 수익. 아무 날 매수 분포와 비교.
- 표본이 몇 개뿐이라 통계 판단 불가 — 사례 나열만.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402

RES = HERE / "results"
SRC = [
    ("2016-06-14", "", "15년 만의 최고(수치 기사 본문 미확인)", "https://www.cnbc.com/2016/06/14/investor-cash-levels-are-consistent-with-recession-bofa.html"),
    ("2016-07-19", "", "15년 만의 최고(수치 기사 본문 미확인)", "https://www.cnbc.com/2016/07/19/investor-cash-levels-highest-in-15-years-according-to-bank-of-america-merrill-lynch-survey.html"),
    ("2022-05-18", 6.1, "5월 6.1%, 전달(4월) 5.5%, 2001-09 이후 최고", "https://www.kitco.com/news/article/2022-05-18/investors-stockpile-cash-highest-levels-two-decades-bofa-survey"),
    ("2022-09-20", 6.1, "9월 6.1%", "https://irishtimes.com/your-money/2022/09/20/fund-managers-are-super-bearish"),
    ("2022-10-18", 6.3, "10월 6.3%, 2001-04 이후 최고", "https://www.kitco.com/news/article/2022-10-18/investors-scream-capitulation-cash-levels-rise-21-year-highs-bofas-survey"),
    ("2026-04-14", 4.3, "4월 4.3%(5% 미만, 비교용)", "https://www.home.saxo/content/articles/equities/bofa-fund-manager-april-survey-is-bearish-positioning-a-bullish-signal-15042026"),
    ("2026-08-18", 3.5, "8월 3.5%(매도 구간, 비교용)", "https://www.benzinga.com/markets/equities/26/08/61270333/bofa-august-fund-manager-survey-wall-street-bullishness-warning-sell-signal"),
]


def main():
    d = data.load()
    px = d["us"]["spx"].ffill()
    px3 = C.lev3(px, d["us"]["DFF"])
    dates = pd.DatetimeIndex([px.index[px.index.searchsorted(pd.Timestamp(s))] for s, *_ in SRC])
    et = C.event_table(dates, px, px3)
    out = pd.DataFrame(SRC, columns=["보도일", "현금비중(%)", "내용", "출처"])
    for c in ("3개월", "6개월", "12개월", "추가하락_1배"):
        out[c] = et[c].values
    out.to_csv(RES / "15E_bofa_cash.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    base = C.any_day(px, px3)
    lines = [f"아무 날 12개월 중간값 {base['12개월'].median():.1%}"]
    for _, r in out.iterrows():
        lines.append(f"{r['보도일']} {r['내용']}: 3개월 {r['3개월']:+.1%}, 6개월 {r['6개월']:+.1%}, 12개월 "
                     + (f"{r['12개월']:+.1%}" if pd.notna(r['12개월']) else "미도래"))
    (RES / "15E_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
