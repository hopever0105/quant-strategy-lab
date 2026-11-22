# -*- coding: utf-8 -*-
"""10단계: 거래 적은 종목의 현실 비용 — 거래대금 분위별로 왕복 비용을 다르게 줬을 때도 남는가
비용 가정(왕복, 매수일 20일 평균 거래대금 5분위 기준, 적음→많음):
  기본    0.3% 일괄
  현실    [2.0%, 1.0%, 0.6%, 0.4%, 0.3%]   (호가 간격·시장충격을 거래대금 적은 쪽에 크게)
  가혹    [4.0%, 2.0%, 1.0%, 0.6%, 0.4%]
같은 비용을 전 종목 동일가중 비교군에도 똑같이 적용.
대상: 1년 수익·샤프 상위(LightGBM), 3년 트레이너 상위(LightGBM), 단순 거래대금 하위 10%
출력: results/10_비용민감도.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd

import data as D
from step5_validate import prep
from step7_portfolio import wf_scores, april_end, stats
from step8_extra import pick_top

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

COSTS = {"기본 0.3%": [0.003] * 5, "현실(거래 적을수록 크게)": [0.02, 0.01, 0.006, 0.004, 0.003],
         "가혹": [0.04, 0.02, 0.01, 0.006, 0.004]}


def build_cost(c, dates, sel, H, cost_of):
    """sel: {Y: [codes]}, cost_of: {(Y, code): 왕복 비용} → 일별 포트폴리오 수익"""
    trs = {}
    for Y, codes in sel.items():
        if not codes:
            continue
        b, e = april_end(dates, Y), april_end(dates, Y + H)
        e = e if e is not None else dates[-1]
        px = c.loc[b:e, codes]
        v = px.ffill() / px.iloc[0]
        kc = np.array([cost_of.get((Y, k), 0.003) for k in codes])
        v = v * (1 - kc / 2)                       # 살 때 절반
        v.iloc[-1] = v.iloc[-1] * (1 - kc / 2)      # 팔 때 절반
        val = v.mean(axis=1)
        r = val.pct_change()
        r.iloc[1] = val.iloc[1] - 1            # 매수일 비용을 다음 날 수익에 합침(매수일은 앞 묶음 매도일과 겹치므로 뺌)
        trs[Y] = r.iloc[1:]
    return pd.DataFrame(trs).mean(axis=1, skipna=True).dropna()


def main():
    c, _ = D.load_prices()
    dates = c.index
    kr = D.load_kospi(dates).pct_change().fillna(0)
    rf = D.load_rf(dates)
    rows = []
    for H, items in [(1, [("수익상위_LGB_1년", "수익|상위10%", "B"), ("샤프상위_LGB_1년", "샤프|상위10%", "B")]),
                     (3, [("트레이너상위_LGB_3년", "트레이너|상위10%", "B")])]:
        df, P, kc = prep(H)
        lq = df.groupby("연도")["log거래대금"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).astype(int)
        key = dict(zip(zip(df["연도"], df["종목코드"]), lq))
        sels = {}
        years = None
        for nm, lab, model in items:
            sc = wf_scores(df, P, H, lab, model)
            years = sorted(df.loc[sc.notna(), "연도"].unique())
            sels[nm] = pick_top(df, sc, years)
        simple = {}
        for Y in years:
            g = df[df["연도"] == Y]
            simple[Y] = list(g.loc[g["log거래대금"].rank(pct=True) <= 0.10, "종목코드"])
        sels[f"단순_거래대금하위10%_{H}년"] = simple
        ew = {Y: list(df.loc[df["연도"] == Y, "종목코드"]) for Y in years}
        for cn, arr in COSTS.items():
            cost_of = {k: arr[q] for k, q in key.items()}
            re = build_cost(c, dates, ew, H, cost_of)
            for nm, sel in sels.items():
                r = build_cost(c, dates, sel, H, cost_of)
                s = stats(r, rf, kr, re)
                q = [key.get((Y, k)) for Y in sel for k in sel[Y]]
                avg_cost = np.mean([arr[x] for x in q if x is not None])
                s.update({"이름": nm, "보유": H, "비용가정": cn, "평균 왕복비용%": avg_cost * 100})
                rows.append(s)
            print(H, cn, "완료", flush=True)
    S = pd.DataFrame(rows)
    first = ["이름", "보유", "비용가정", "평균 왕복비용%"]
    S = S[first + [k for k in S.columns if k not in first]]
    S.round(3).to_csv(D.OUT / "10_비용민감도.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    cols = first + ["CAGR%", "샤프", "최대낙폭%", "전종목 CAGR%", "전종목대비 알파%(연)", "전종목대비 알파t", "코스피 CAGR%",
                    "코스피대비 알파%(연)", "코스피대비 알파t", "코스피대비 이긴해"]
    print(S[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
