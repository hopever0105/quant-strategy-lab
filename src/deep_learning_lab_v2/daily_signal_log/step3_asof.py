# -*- coding: utf-8 -*-
"""보완 2: 미래정보 점검. 그 날짜까지의 자료만 있다고 치고(upto) 다시 계산한 그 날 신호가, 전체 자료로 계산한 신호와 같은지.
기록기가 오늘 기록한 신호가 나중에 자료가 늘어도 바뀌지 않는다는 근거."""
import sys, numpy as np, pandas as pd
import recorder as r
full = pd.read_pickle("results/build_full.pkl")
dates = ["2025-06-10", "2026-03-04", "2026-11-11", "2026-11-27", "2026-12-03"]
rows = []
for ds in dates:
    d = pd.Timestamp(ds)
    t = r.build(use_yahoo=True, upto=d)[0]
    a = t[t.date == d].set_index("code"); b = full[full.date == d].set_index("code")
    for code in a.index:
        rows.append({"날짜": ds, "코드": code, "pct_asof": a.loc[code, "pct"], "pct_full": b.loc[code, "pct"],
                     "신호_asof": bool(a.loc[code, "signal"]), "신호_full": bool(b.loc[code, "signal"]),
                     "금액_asof": a.loc[code, "weight"], "금액_full": b.loc[code, "weight"], "비교": "같음" if (abs(a.loc[code, "pct"] - b.loc[code, "pct"]) < 1e-12 and a.loc[code, "signal"] == b.loc[code, "signal"]) else "다름"})
    print(ds, "완료", flush=True)
o = pd.DataFrame(rows); o.to_csv("results/미래정보점검.csv", index=False, encoding="utf-8-sig"); print(o.to_string())
