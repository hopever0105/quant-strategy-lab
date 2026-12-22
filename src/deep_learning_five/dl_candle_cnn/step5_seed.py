# -*- coding: utf-8 -*-
"""보완 3회차 (다): 시드 흔들림 — 같은 설정(5일 목표, 32·64·128) 시드 0(pred_base) vs 시드 1(pred_base_s1)
- 날짜별 두 예측의 순위 상관(평균·최소), 블록별
- IC(5일): 시드 0, 시드 1, 두 시드 평균 — 전체·블록별
- 전략: 주간 상위 10%·월간 하위 10% 제외 — 시드 0 / 1 / 평균
출력: results/5_시드.csv, results/5_전략.csv 등
"""
import sys

import numpy as np
import pandas as pd

import cc_lib as C
import eval_common as EC

sys.stdout.reconfigure(encoding="utf-8")
rows, items = [], []
for name in ["KR", "US"]:
    EC.mk_of(name)
    a = pd.read_pickle(C.WORK / f"pred_base_{name}.pkl")
    b = pd.read_pickle(C.WORK / f"pred_base_s1_{name}.pkl")
    m = a.merge(b[["d", "code", "p"]], on=["d", "code"], suffixes=("", "_1"))
    m["p_avg"] = (m["p"].groupby(m["d"]).rank(pct=True) + m["p_1"].groupby(m["d"]).rank(pct=True)) / 2
    rc = m.groupby("d").apply(lambda g: g["p"].rank().corr(g["p_1"].rank()))
    blk = ((rc.index.year - 2005) // 3) * 3 + 2005
    for lab, s in [("전체", rc)] + [(f"블록 {k}", s) for k, s in rc.groupby(blk)]:
        rows.append({"시장": name, "구분": "시드 0·1 예측 순위 상관", "범위": lab, "값": s.mean(), "최소": s.min()})
    for col, lab in [("p", "시드 0"), ("p_1", "시드 1"), ("p_avg", "두 시드 평균")]:
        ic = C.ic_series(m.assign(sc=m[col]), "sc", "ret")
        rows.append({"시장": name, "구분": f"IC {lab}", "범위": "전체", "값": ic.mean(), "t": ic.mean() / ic.std() * np.sqrt(len(ic))})
        for k, s in ic.groupby(((ic.index.year - 2005) // 3) * 3 + 2005):
            rows.append({"시장": name, "구분": f"IC {lab}", "범위": f"블록 {k}", "값": s.mean(), "t": s.mean() / s.std() * np.sqrt(len(s))})
    for col, lab in [("p", "시드 0"), ("p_1", "시드 1"), ("p_avg", "두 시드 평균")]:
        sc = m.copy()
        sc["p"] = m[col]
        items += [(f"{lab} 주간 상위10", name, sc, {}), (f"{lab} 하위10 제외 월간", name, sc, {"q": 0.9, "freq": "M", "target": "ret21"})]
    C.p(f"  [{name}] 시드 순위 상관 평균 {rc.mean():.3f} (최소 {rc.min():.3f})")
df = EC.run("5", items, cost_mults=(1.0,), log=C.p)
pd.DataFrame(rows).to_csv(C.OUT / "5_시드.csv", index=False, encoding="utf-8-sig")
for r in rows:
    if r["범위"] == "전체" or r["구분"].startswith("시드"):
        C.p(f"  [시드] {r['시장']} {r['구분']} {r['범위']}: {r['값']:.4f}" + (f" (t {r['t']:.2f})" if "t" in r and pd.notna(r.get("t")) else ""))
