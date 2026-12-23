# -*- coding: utf-8 -*-
"""이벤트 반응(설명용, 보완 대상 아님): 공시 종류별 초과수익
- t0 = 접수일(주말·휴일이면 다음 거래일). 시각을 몰라 t0 수익은 '참고'(장중 공시면 반응 포함, 장 뒤 공시면 미포함).
- t1 = 다음 거래일 종가 수익(장 뒤 공시의 첫 반응), 표류 = t2~t6(5일)·t2~t22(21일) 누적. 진입 가능한 첫 시점은 t1 종가 → 표류가 매매 가능 부분.
- 초과수익 = 종목 일간 수익 − 그날 유니버스(거래대금 상위 500) 동일가중 수익.
- t 값: 같은 날 이벤트는 평균해 하루 1개로 만든 뒤 날짜 평균의 t(같은 날 몰림 보정).
- 나눠 보기: 점수(+1/−1)·희석·많은 종류, 유니버스 안/밖(대형·유동성 큰 종목 여부), 2015~2020 / 2021~2026.
출력: results/1b_이벤트.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ds_lib as S

sys.stdout.reconfigure(encoding="utf-8")
p = S.p
t0 = time.time()
mk = S.mkt()
R = mk["R"].astype("float64")
U = mk["U"].reindex(R.index).fillna(False)
mret = R.where(U).mean(axis=1)
AR = R.sub(mret, axis=0)
cidx = R.index
cols = R.columns
disc = S.disc_table()
x = disc[disc["code"].isin(cols)].copy()
x = x[~x["report_nm"].str.startswith("[")]           # 정정 공시는 이벤트에서 뺌(원 공시 반응만)
pos = cidx.searchsorted(x["dt"].values)
x = x[pos + 22 < len(cidx)]
pos = cidx.searchsorted(x["dt"].values)
ci = cols.get_indexer(x["code"])
A = AR.values
x["ar0"] = A[pos, ci]
x["ar1"] = A[pos + 1, ci]
x["car5"] = np.nansum(np.stack([A[pos + k, ci] for k in range(2, 7)]), axis=0)
x["car21"] = np.nansum(np.stack([A[pos + k, ci] for k in range(2, 23)]), axis=0)
x["inuni"] = U.values[pos, ci]
x["t0d"] = cidx[pos]
x = x[np.isfinite(x["ar1"])]
p(f"이벤트 {len(x):,}건 (가격 자료 종목·정정 제외)")


def stat(g, col):
    s = g.groupby("t0d")[col].mean()
    return s.mean(), s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan


rows = []


def add(name, g):
    if len(g) < 50:
        return
    r = {"묶음": name, "건수": len(g)}
    for c in ["ar0", "ar1", "car5", "car21"]:
        r[c], r[c + " t"] = stat(g, c)
    rows.append(r)
    p(f"{name:40s} {len(g):7,}건  t0 {r['ar0']:+.2%}  t1 {r['ar1']:+.2%}(t {r['ar1 t']:.1f})  "
      f"t2~6 {r['car5']:+.2%}(t {r['car5 t']:.1f})  t2~22 {r['car21']:+.2%}(t {r['car21 t']:.1f})")


add("좋은 공시(+1) 전체", x[x["s"] > 0])
add("나쁜 공시(−1) 전체", x[x["s"] < 0])
add("0점 공시 전체", x[x["s"] == 0])
add("희석 공시", x[x["dil"] > 0])
for nm, g in [("유니버스 안", x[x["inuni"]]), ("유니버스 밖", x[~x["inuni"]])]:
    add(f"좋은 공시 · {nm}", g[g["s"] > 0])
    add(f"나쁜 공시 · {nm}", g[g["s"] < 0])
for nm, a, b in [("2015~2020", "2015", "2021"), ("2021~2026", "2021", "2027")]:
    g = x[(x["dt"] >= a) & (x["dt"] < b)]
    add(f"좋은 공시 · {nm}", g[g["s"] > 0])
    add(f"나쁜 공시 · {nm}", g[g["s"] < 0])
x["kind2"] = x["kind"].str.replace(r"\(.*$", "", regex=True)
top = x["kind2"].value_counts()
for k in top[top >= 300].index[:30]:
    add(f"종류: {k}", x[x["kind2"] == k])
pd.DataFrame(rows).to_csv(S.OUT / "1b_이벤트.csv", index=False, encoding="utf-8-sig")
pd.to_pickle(x[["code", "dt", "kind2", "s", "dil", "ar0", "ar1", "car5", "car21", "inuni"]], S.WORK / "events.pkl")
p(f"끝 {time.time() - t0:.0f}초")
