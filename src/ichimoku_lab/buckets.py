# -*- coding: utf-8 -*-
"""구름에서 몇 % 위/아래에 있느냐에 따라 다음 1주·4주 수익이 다른가 (11개 지수 주봉, 현지 통화)
python buckets.py → results/buckets.csv
- 거리 = 종가 ÷ 구름 상단 − 1 (구름 위), 종가 ÷ 구름 하단 − 1 (구름 아래), 구름 안은 따로
- 비교로 40주선 대비 거리도 같은 구간으로
- 다음 수익은 그 주 금요일 종가에 사서 1주·4주 뒤 금요일 종가까지(현금 수익 뺀 초과)
"""
import numpy as np
import pandas as pd

import data
import ichimoku as ic
from run import bars_and_returns

d = data.load()
rows = []
for t in d["index"]:
    b, r, rc, mac, cur, per = bars_and_returns(d, t, "W")
    I = ic.ichimoku(b)
    c = b["c"]
    f1 = r.shift(-1) - rc.shift(-1)
    f4 = (1 + r).rolling(4).apply(np.prod, raw=True).shift(-4) - (1 + rc).rolling(4).apply(np.prod, raw=True).shift(-4)
    dist = np.where(c > I["top"], c / I["top"] - 1, np.where(c < I["bot"], c / I["bot"] - 1, 0.0))
    ma = c / c.rolling(40).mean() - 1
    df = pd.DataFrame({"t": t, "구름": dist, "구름안": (c <= I["top"]) & (c >= I["bot"]), "40주선": ma,
                       "f1": f1, "f4": f4}, index=b.index)
    df = df[I["top"].notna() & ma.notna()]
    rows.append(df)
D = pd.concat(rows).dropna(subset=["f1"])
bins = [-np.inf, -0.15, -0.10, -0.05, -1e-12, 1e-12, 0.05, 0.10, 0.15, 0.20, np.inf]
lab = ["−15% 아래", "−15~−10%", "−10~−5%", "−5~0%", "구름 안 / 선 위 0", "0~+5%", "+5~+10%", "+10~+15%", "+15~+20%", "+20% 위"]
out = []
for per_lo, per_hi in [("1929", "2026"), ("1990", "2007"), ("2008", "2026")]:
    S = D[(D.index >= pd.Timestamp(per_lo)) & (D.index <= pd.Timestamp(f"{per_hi}-12-31"))]
    for col in ["구름", "40주선"]:
        x = S[col].copy()
        cut = pd.cut(x, bins, labels=lab)
        if col == "구름":
            cut = cut.astype(object)
            cut[S["구름안"].values] = "구름 안 / 선 위 0"
        g = S.groupby(cut)
        for k in lab:
            if k not in g.groups:
                continue
            s = S.loc[g.groups[k]]
            out.append({"기간": f"{per_lo}~{per_hi}", "기준": col, "거리": k, "주 수": len(s),
                        "다음 1주 초과(평균)": s["f1"].mean(), "다음 4주 초과(평균)": s["f4"].mean(),
                        "4주 플러스 비율": (s["f4"] > 0).mean(),
                        "4주 t": s["f4"].mean() / (s["f4"].std() / np.sqrt(len(s) / 4))})
O = pd.DataFrame(out)
O.to_csv(data.HERE / "results" / "buckets.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
for (p, k), g in O.groupby(["기간", "기준"], sort=False):
    print(f"== {p} {k}")
    print(g.drop(columns=["기간", "기준"]).assign(**{"다음 1주 초과(평균)": lambda z: (z["다음 1주 초과(평균)"] * 100).round(2),
          "다음 4주 초과(평균)": lambda z: (z["다음 4주 초과(평균)"] * 100).round(2)}).round(2).to_string(index=False))
