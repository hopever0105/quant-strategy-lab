# -*- coding: utf-8 -*-
"""살아남은 종목 신호를 포트폴리오로: 구름 상단 ÷ 40주선(낮을수록 좋음), 거래대금 비율(낮을수록 좋음)

python stocks_port.py → results/stk_port2*.csv
- 유니버스: 주간 거래대금 52주 평균(최근 4주 제외) 50억 이상(국내 상장폐지 포함), 4주마다 리밸런싱, 동일가중
- 비용: 편도 0.3% (2배 0.6%도), 바뀐 종목 비율만큼
"""
import numpy as np
import pandas as pd

import backtest as bt
import stocks as S


def main():
    d = S.ohlc_panel.load(log=lambda *a, **k: None)
    c, h, l, a = S.weekly(d)
    F = S.features(c, h, l, a)
    base, cl, vr = "40주선 이격(200일선 대비)", "구름 상단 이격", "거래대금 비율(52주)"
    cr = (1 + F[cl]) / (1 + F[base]) - 1  # = 40주선 ÷ 구름 상단 − 1 (높을수록 좋음: 구름 상단이 40주선보다 낮음)
    fwd = c.ffill().shift(-4) / c - 1
    liq = (a.shift(4).rolling(52, min_periods=40).mean() >= 5e9) & c.notna()  # 52주 평균(최근 4주 제외): 거래 급증 종목 쏠림 방지
    Y = fwd.where(liq)
    dts = [x for x in c.index[::4] if x >= pd.Timestamp("2000-06-30") and x <= fwd.dropna(how="all").index[-1]]
    sig = {"구름 신호": cr.where(liq), "거래대금 신호": (-F[vr]).where(liq)}
    sig["둘 합(순위 평균)"] = (sig["구름 신호"].rank(axis=1, pct=True) + sig["거래대금 신호"].rank(axis=1, pct=True)) / 2
    rows, R = [], {}
    for cost in (0.003, 0.006):
        ew = []
        for dt in dts:
            ew.append(Y.loc[dt].dropna().mean())
        ew = pd.Series(ew, index=dts)
        R[f"유니버스 동일가중"] = ew
        for nm, s in sig.items():
            for q, side in [(0.8, "상위 20%"), (0.2, "하위 20%"), (0.2, "하위 20% 제외")]:
                rets, prev = [], set()
                for dt in dts:
                    x, y = s.loc[dt], Y.loc[dt]
                    ok = x.notna() & y.notna()
                    rk = x[ok].rank(pct=True)
                    names = set(rk[rk > q].index) if side in ("상위 20%", "하위 20% 제외") else set(rk[rk <= q].index)
                    turn = len(names - prev) / max(len(names), 1) if prev else 1.0
                    rets.append(y[list(names)].mean() - cost * 2 * turn)
                    prev = names
                R[f"{nm} {side}"] = pd.Series(rets, index=dts)
        for k, s in R.items():
            eq = (1 + s).cumprod()
            yrs = len(s) * 4 / 52
            ex = s - ew
            yr = (1 + s).groupby(s.index.year).prod() / (1 + ew).groupby(ew.index.year).prod() - 1
            rows.append({"비용(편도)": cost, "전략": k, "연수익률": eq.iloc[-1] ** (1 / yrs) - 1,
                         "변동성": s.std() * np.sqrt(13), "샤프(현금 0)": s.mean() / s.std() * np.sqrt(13),
                         "최대낙폭": (eq / eq.cummax() - 1).min(), "동일가중 대비 연 초과": ex.mean() * 13,
                         "초과 t": bt.nw_t(ex.values, lag=2) if k != "유니버스 동일가중" else np.nan,
                         "동일가중 이긴 해": f"{(yr > 0).sum()}/{len(yr)}",
                         "2013~ 연 초과": ex[ex.index >= pd.Timestamp('2013-01-01')].mean() * 13})
        if cost == 0.003:
            pd.DataFrame(R).to_csv(S.OUT / "stk_port2_returns.csv", encoding="utf-8-sig")
            yrt = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in R.items()})
            yrt.to_csv(S.OUT / "stk_port2_yearly.csv", encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df.to_csv(S.OUT / "stk_port2.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(main().round(3).to_string())
