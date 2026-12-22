# -*- coding: utf-8 -*-
"""보완 2: 저변동 비율 주변값(10·20·30·50%) × 예측기(LSTM·60일 변동성), 비용 뒤 → results/4_비율.csv
+ 국면: 지수 200일선 아래 달만 / 위 달만의 동일가중 대비 월 초과 평균(저변동30)"""
import sys

import numpy as np
import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
C, EC, CB, E = V.C, V.EC, V.CB, V.E
START = pd.Timestamp("2005-01-01")
rows = []
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    tg = V.targets(mk, meta, name)
    px = (1 + mk["bench"].fillna(0)).cumprod()
    up = (px > px.rolling(200, min_periods=150).mean())
    for pk in ["base", "hv60"]:
        if pk == "hv60":
            pr = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
            pr["pv"] = tg["hv60"].values
        else:
            pr = pd.read_pickle(V.WORK / f"pred_{pk}_{name}.pkl")
        pr = pr[(pr["d"] >= START) & pr["pv"].notna()].reset_index(drop=True)
        pr["p"] = -pr["pv"]
        ew = EC.ew_of(name, pr["d"].min())
        for q in (0.1, 0.2, 0.3, 0.5):
            met, res, W, WS = C.evaluate(mk, pr, ew, f"{pk} 저변동{int(q * 100)}", q=q, freq="M", target="ret21")
            r = res["ret"][res["ret"].index >= pr["d"].min()]
            ex = E.to_month(r) - E.to_month(ew.reindex(r.index).fillna(0))
            upm = up.resample("ME").last()
            upm.index = upm.index.to_period("M")
            reg = upm.shift(1).reindex(ex.index)          # 그 달 시작 전(전달 말) 지수가 200일선 위인지
            row = {"시장": name, "예측기": pk, "비율": q, "CAGR": met["연수익(CAGR)"], "MDD": met["최대낙폭"], "포트 변동성": float(r.std() * np.sqrt(252)),
                   "동일가중 대비 알파": met["동일가중 대비 알파"], "t": met["동일가중 대비 t"], "앞 t": met["앞 동일가중 대비 t"], "뒤 t": met["뒤 동일가중 대비 t"],
                   "200일선 위 달 월 초과": ex[reg == True].mean(), "200일선 아래 달 월 초과": ex[reg == False].mean()}  # noqa: E712
            rows.append(row)
            V.p(f"  {name} {pk} 저변동{int(q * 100)}: CAGR {row['CAGR']:.1%} MDD {row['MDD']:.1%} 변동성 {row['포트 변동성']:.1%} | 알파 {row['동일가중 대비 알파']:+.1%} (t {row['t']:.2f}, 앞 {row['앞 t']:.2f} 뒤 {row['뒤 t']:.2f}) | 월 초과 위 {row['200일선 위 달 월 초과']:+.2%} 아래 {row['200일선 아래 달 월 초과']:+.2%}")
pd.DataFrame(rows).to_csv(V.OUT / "4_비율.csv", index=False, encoding="utf-8-sig")
