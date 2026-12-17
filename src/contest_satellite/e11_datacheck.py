# -*- coding: utf-8 -*-
"""E11 데이터 검사(규칙 3: 요약하지 않고 출력·기록). 대회 가격(cache/panel.pkl 확장판 포함) + 위성 바구니(오토인코더 상위 5, 5일마다) 일간 수익."""
import os, sys
os.environ["BUF"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import e11_contest as E
P = E.X.panel(); c = P["c"]; r = c.pct_change(fill_method=None)
lim = pd.Series(np.where(r.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=r.index)
over = r.abs().gt(lim + 0.005, axis=0)
print("가격 자료", c.index[0].date(), "~", c.index[-1].date(), "종목", c.shape[1])
print("가격제한폭 초과(±15%/±30% + 0.5%p) 건수:", int(over.sum().sum()), "/ 2015-06-15 이전", int(over[r.index < "2015-06-15"].sum().sum()))
# 위성 바구니 일간 수익 (2005~, 5영업일마다 다시 고름, 동일가중, 비용 제외)
idx = c.index; days = idx[(idx >= "2005-03-01")]
hold = []; daily = []
for j, t in enumerate(days[:-1]):
    if j % 5 == 0:
        hold = E.pick("ae", t)[:5]
    nxt = days[j + 1]
    daily.append((nxt, r.loc[nxt].reindex(hold).fillna(0).mean() if hold else 0.0))
s = pd.Series(dict(daily)).dropna()
k = P["kospi"].reindex(c.index).ffill().pct_change().reindex(s.index)
print("위성 바구니 일간 수익 상위 5일:"); print((s.nlargest(5) * 100).round(2).to_string())
print("하위 5일:"); print((s.nsmallest(5) * 100).round(2).to_string())
print("변동성 배수(위성/코스피):", round(s.std() / k.std(), 2), " 연수익(비용 전):", round(((1 + s).prod() ** (252 / len(s)) - 1) * 100, 1), "%, 코스피", round(((1 + k.fillna(0)).prod() ** (252 / len(k)) - 1) * 100, 1), "%")
