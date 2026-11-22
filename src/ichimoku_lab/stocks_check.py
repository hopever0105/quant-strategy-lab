# -*- coding: utf-8 -*-
"""종목 단위 강건성: 살아남은 두 신호(40주선 통제 후 구름 상단 이격, 거래대금 급증)를 기간·유동성·1년 전 값으로 다시 확인

python stocks_check.py → results/stk_robust.csv
- 기간: 2000~2012 / 2013~2026
- 유동성: 주간 거래대금 4주 평균 5억 / 50억 / 200억 이상
- 1년 전 값(52주 지연)으로 바꿔도 남으면 '시점 신호'가 아니라 종목 고유 특성 → 장부 3번과 같은 방식
- 보유 기간 1주 / 4주 / 13주
- 구름 상단 이격 − 40주선 이격 차이 = 구름(26주 전 중간값)이 40주 평균보다 얼마나 낮은가 → 직접 분해
"""
import numpy as np
import pandas as pd

import stocks as S

OUT = S.OUT


def main():
    d = S.ohlc_panel.load(log=lambda *a, **k: None)
    c, h, l, a = S.weekly(d)
    F = S.features(c, h, l, a)
    cf = c.ffill()
    base, cl, vr = "40주선 이격(200일선 대비)", "구름 상단 이격", "거래대금 비율(52주)"
    top = c / (1 + F[cl])
    ma40 = c / (1 + F[base])
    F["구름 상단 ÷ 40주선 − 1"] = top / ma40 - 1
    rows = []
    for Hh in (1, 4, 13):
        fwd = cf.shift(-Hh) / c - 1
        for minamt in (5e8, 5e9, 2e10):
            liq = (a.rolling(4, min_periods=4).mean() >= minamt) & c.notna()
            Y = fwd.where(liq)
            dates_all = c.index[c.index >= pd.Timestamp("2000-06-30")][::Hh]
            last = fwd.dropna(how="all").index[-1]
            dates_all = [x for x in dates_all if x <= last]
            for lo, hi in [("2000", "2012"), ("2013", "2026"), ("2000", "2026")]:
                dts = [x for x in dates_all if pd.Timestamp(f"{lo}-01-01") <= x <= pd.Timestamp(f"{hi}-12-31")]
                if Hh != 4 and (lo, hi) != ("2000", "2026"):
                    continue
                if minamt != 5e8 and Hh != 4:
                    continue
                for model, X in [("40주선 + 구름 상단", {base: F[base], cl: F[cl]}),
                                 ("구름 상단 ÷ 40주선 단독", {"구름 상단 ÷ 40주선 − 1": F["구름 상단 ÷ 40주선 − 1"]}),
                                 ("40주선 + 구름 상단 (1년 전 값)", {base: F[base].shift(52), cl: F[cl].shift(52)}),
                                 ("거래대금 비율 단독", {vr: F[vr]}),
                                 ("40주선 + 구름 상단 + 거래대금 비율 + 26주 수익",
                                  {base: F[base], cl: F[cl], vr: F[vr], "후행스팬(26주 수익)": F["후행스팬(26주 수익)"]})]:
                    Xu = {k: v.where(liq) for k, v in X.items()}
                    o, _ = S.fm(Y, Xu, dts)
                    for k, (m, t) in o.items():
                        rows.append({"보유(주)": Hh, "최소 주간 거래대금(억)": minamt / 1e8, "기간": f"{lo}~{hi}", "모형": model,
                                     "특징": k, "계수": m, "t": t, "날짜 수": len(dts)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stk_robust.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(main().round(4).to_string())
