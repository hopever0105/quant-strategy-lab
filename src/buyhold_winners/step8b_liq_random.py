# -*- coding: utf-8 -*-
"""8b: 거래대금 맞춘 무작위 대조 — 3년 규칙의 초과수익이 '거래 적은 종목' 효과뿐인지
해마다 고른 종목과 거래대금(매수일 20일 평균) 5분위 구성이 같게 무작위로 100회 → 전략 CAGR의 백분위
+ 단순 규칙 비교: 거래대금 하위 10% 종목 전부 / 하위 20% 동일가중 (머신러닝 없이)
출력: results/8b_거래대금맞춘무작위.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd

import data as D
from step5_validate import prep
from step7_portfolio import wf_scores, build, stats
from step8_extra import pick_top, PICKS

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
H = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # 보유 연수 (python 파일 1 → 1년)
SUF = "" if H == 3 else f"_{H}년"


def main():
    c, _ = D.load_prices()
    dates = c.index
    kr = D.load_kospi(dates).pct_change().fillna(0)
    rf = D.load_rf(dates)
    df, P, kc = prep(H)
    lq = df.groupby("연도")["log거래대금"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    rng = np.random.default_rng(1)
    out = []
    years = None
    for nm, lab, model in PICKS:
        sc = wf_scores(df, P, H, lab, model)
        years = sorted(df.loc[sc.notna(), "연도"].unique())
        sel = pick_top(df, sc, years)
        br = build(c, dates, sel, H)
        bc = (1 + br).prod() ** (252 / len(br)) - 1
        cg = []
        for i in range(100):
            rs = {}
            for Y in years:
                g = df[df["연도"] == Y]
                qs = lq[g.index[g["종목코드"].isin(sel[Y])]].value_counts()
                pick = []
                for q, k in qs.items():
                    pool = g.loc[lq[g.index] == q, "종목코드"].values
                    pick += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
                rs[Y] = pick
            rr = build(c, dates, rs, H)
            cg.append((1 + rr).prod() ** (252 / len(rr)) - 1)
        out.append({"이름": nm, "전략CAGR%": bc * 100, "거래대금맞춘무작위 중앙%": np.median(cg) * 100,
                    "무작위 5%": np.percentile(cg, 5) * 100, "무작위 95%": np.percentile(cg, 95) * 100,
                    "전략 백분위": (np.array(cg) < bc).mean() * 100,
                    "고른 종목 거래대금 5분위(적음→많음)%": str((pd.concat([lq[df.index[(df["연도"] == Y) & df["종목코드"].isin(sel[Y])]]
                                                               for Y in years]).value_counts(normalize=True)
                                                       .sort_index() * 100).round(0).tolist())})
        print(nm, "완료", flush=True)
    ew = {Y: list(df.loc[df["연도"] == Y, "종목코드"]) for Y in years}
    re = build(c, dates, ew, H)
    for frac in [0.10, 0.20]:
        s_ = {}
        for Y in years:
            g = df[df["연도"] == Y]
            q = g["log거래대금"].rank(pct=True)
            s_[Y] = list(g.loc[q <= frac, "종목코드"])
        r = build(c, dates, s_, H)
        st = stats(r, rf, kr, re)
        out.append({"이름": f"단순: 거래대금 하위 {int(frac * 100)}% 전부", "전략CAGR%": st["CAGR%"],
                    "샤프": st["샤프"], "최대낙폭%": st["최대낙폭%"], "전종목대비 알파%": st["전종목대비 알파%(연)"],
                    "전종목대비 t": st["전종목대비 알파t"], "코스피대비 알파%": st["코스피대비 알파%(연)"],
                    "코스피대비 t": st["코스피대비 알파t"]})
    O = pd.DataFrame(out)
    O.round(2).to_csv(D.OUT / f"8b_거래대금맞춘무작위{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 20)
    print(O.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
