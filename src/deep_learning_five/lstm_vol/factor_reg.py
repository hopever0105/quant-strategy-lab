# -*- coding: utf-8 -*-
"""요인 회귀: python factor_reg.py <결과 접두사> <예측기들>  — 저변동30·역변동성(비용 뒤) 매수 수익을 요인에 회귀 → results/<접두사>_요인회귀.csv"""
import sys

import numpy as np
import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
prefix, preds = sys.argv[1], sys.argv[2].split(",")
C, EC, CB = V.C, V.EC, V.CB
START = pd.Timestamp("2005-01-01")
rows = []
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    tg = V.targets(mk, meta, name)
    f, fcols = CB.factors(mk)
    for pk in preds:
        if pk in ("hv20", "hv60"):
            pr = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
            pr["pv"] = tg[pk].values
        else:
            pr = pd.read_pickle(V.WORK / f"pred_{pk}_{name}.pkl")
        pr = pr[(pr["d"] >= START) & pr["pv"].notna()].reset_index(drop=True)
        pr["p"] = -pr["pv"]
        ew = EC.ew_of(name, pr["d"].min())
        for lab, kw in [("저변동30", {"q": 0.3}), ("고변동10 제외", {"q": 0.9})]:
            met, res, W, WS = C.evaluate(mk, pr, ew, lab, freq="M", target="ret21", **kw)
            r = res["ret"][res["ret"].index >= pr["d"].min()]
            row = CB.freg(r, f, fcols)
            rows.append({"시장": name, "예측기": pk, "설정": lab, **row})
            V.p(f"  [요인] {name} {pk} {lab}: 알파 {row['알파(연)']:+.1%} (t {row['알파t']:.2f}) " + " ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in fcols))
pd.DataFrame(rows).to_csv(V.OUT / f"{prefix}_요인회귀.csv", index=False, encoding="utf-8-sig")
