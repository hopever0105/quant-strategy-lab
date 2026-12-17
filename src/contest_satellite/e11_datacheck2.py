# -*- coding: utf-8 -*-
import os, sys
os.environ["BUF"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import e11_contest as E
P = E.X.panel(); c = P["c"]; r = c.pct_change(fill_method=None)
over = r.abs() > 0.305
st = over.stack(); st = st[st]
first_day = c.shift(1).isna()           # 전날 가격 없음(상장 첫날·거래 재개)
prev_gap = c.shift(1).notna() & c.shift(2).isna()
kind = []
for (d, k) in st.index:
    elig = bool(P["elig"].loc[d, k]) if k in P["elig"].columns else False
    kind.append(("재개/상장 다음날" if prev_gap.loc[d, k] else "연속 거래") + (" · 매수가능" if elig else ""))
print(pd.Series(kind).value_counts().to_string())
t = pd.Timestamp("2023-11-03"); h = E.pick("ae", t)[:5]
print("2023-11-03 고른 5종목 다음 영업일 수익(%):", (r.loc["2023-11-06", h] * 100).round(1).to_dict())
