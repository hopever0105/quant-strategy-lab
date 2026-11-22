# -*- coding: utf-8 -*-
"""구름 상단 이격 효과가 알려진 요인(모멘텀·52주 고점·복권형 급등·변동성)으로 설명되는지

python stocks_explain.py → results/stk_explain.csv
- 12-1 모멘텀: 4주 전 종가 ÷ 52주 전 종가 − 1
- 52주 고점 근접: 종가 ÷ 52주 최고가
- 최대 주간 상승(52주): 복권형 급등(MAX 효과)
- 26주 변동성
주간 거래대금 52주 평균(최근 4주 제외) 50억 이상, 4주 보유, 2000~2026 / 2013~2026
"""
import numpy as np
import pandas as pd

import stocks as S


def main():
    d = S.ohlc_panel.load(log=lambda *a, **k: None)
    c, h, l, a = S.weekly(d)
    F = S.features(c, h, l, a)
    r = c.pct_change()
    C = {"12-1 모멘텀": c.shift(4) / c.shift(52) - 1, "52주 고점 근접": c / h.rolling(52, min_periods=40).max(),
         "최대 주간 상승(52주)": r.rolling(52, min_periods=40).max(), "26주 변동성": r.rolling(26, min_periods=20).std()}
    base, cl, vr = "40주선 이격(200일선 대비)", "구름 상단 이격", "거래대금 비율(52주)"
    fwd = c.ffill().shift(-4) / c - 1
    liq = (a.shift(4).rolling(52, min_periods=40).mean() >= 5e9) & c.notna()  # 52주 평균(최근 4주 제외): 거래 급증 종목 쏠림 방지
    Y = fwd.where(liq)
    rows = []
    for lo in ("2000", "2013"):
        dts = [x for x in c.index[::4] if x >= pd.Timestamp(f"{lo}-06-30") and x <= fwd.dropna(how="all").index[-1]]
        models = {"40주선 + 구름 상단": [base, cl],
                  "+ 12-1 모멘텀": [base, cl, "12-1 모멘텀"],
                  "+ 52주 고점 근접": [base, cl, "52주 고점 근접"],
                  "+ 최대 주간 상승": [base, cl, "최대 주간 상승(52주)"],
                  "+ 26주 변동성": [base, cl, "26주 변동성"],
                  "+ 네 요인 전부": [base, cl, "12-1 모멘텀", "52주 고점 근접", "최대 주간 상승(52주)", "26주 변동성"],
                  "+ 네 요인 + 거래대금 비율": [base, cl, "12-1 모멘텀", "52주 고점 근접", "최대 주간 상승(52주)", "26주 변동성", vr],
                  "거래대금 비율 + 네 요인 전부": [vr, "12-1 모멘텀", "52주 고점 근접", "최대 주간 상승(52주)", "26주 변동성", base]}
        AL = {**F, **C}
        for nm, ks in models.items():
            o, _ = S.fm(Y, {k: AL[k].where(liq) for k in ks}, dts)
            for k, (m, t) in o.items():
                rows.append({"시작": lo, "모형": nm, "특징": k, "계수": m, "t": t})
    df = pd.DataFrame(rows)
    df.to_csv(S.OUT / "stk_explain.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(main().round(4).to_string())
