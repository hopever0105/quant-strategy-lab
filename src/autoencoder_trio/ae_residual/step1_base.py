# -*- coding: utf-8 -*-
"""1단계(기본): 오토인코더(k=4, 시드 0·1)·주성분분석(k=4) 복원 → 점수 → 주간(다음 5일)·월간(다음 21일) 평가
python step1_base.py [시장들 KR,US]
출력: work/pred_<점수>_<시장>.pkl, results/1_전략.csv·_분위.csv·_연도별.csv·_데이터검사_포트.csv, results/1_순위상관.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["KR", "US"]
EC = A.EC
START = pd.Timestamp("2005-01-01")
p = A.p
t0 = time.time()
CORR = []


def scores(name):
    meta = A.meta_of(name)
    r, c = A.paths(name)
    rec_ae = A.recon_wf(c, meta, name, "ae4", kind="ae", seeds=(0, 1), k=4)
    rec_pc = A.recon_wf(c, meta, name, "pca4", kind="pca", k=4)
    e_ae = c - rec_ae
    e_pc = c - rec_pc
    sc = {
        "ae_res5": -e_ae[:, -5:].mean(1),
        "pca_res5": -e_pc[:, -5:].mean(1),
        "ae_err": -(e_ae ** 2).mean(1),
        "dist5": -c[:, -5:].mean(1),
        "rev5z": -(c[:, -1] - c[:, -6]),
        "rev5": -r[:, -5:].sum(1),
        "rev21": -r[:, -21:].sum(1),
    }
    ok = ~np.isnan(rec_ae[:, 0])
    p(f"  {name}: 복원 있는 표본 {ok.sum():,} / {len(ok):,}, 복원 오차(제곱 평균) 오토인코더 {np.nanmean(e_ae[ok] ** 2):.3f} · 주성분 {np.nanmean(e_pc[ok] ** 2):.3f} · 경로 분산 {np.mean(c[ok] ** 2):.3f}")
    out = {}
    for k, v in sc.items():
        v = np.where(ok, v, np.nan)
        pr = A.pred_frame(meta, v)
        pr = pr[pr["d"] >= START].reset_index(drop=True)
        pd.to_pickle(pr, A.WORK / f"pred_{k}_{name}.pkl")
        out[k] = pr
    # 점수끼리 날짜별 순위 상관(월말 표본 평균)
    base = out["ae_res5"][["d", "code", "p"]].rename(columns={"p": "ae_res5"})
    for k in sc:
        if k == "ae_res5":
            continue
        base = base.merge(out[k][["d", "code", "p"]].rename(columns={"p": k}), on=["d", "code"])
    ms = base[base["d"].isin(base.groupby(base["d"].dt.to_period("M"))["d"].max())]
    cm = ms.groupby("d").apply(lambda g: g.drop(columns=["d", "code"]).rank().corr()).groupby(level=1).mean()
    cm = cm.loc[list(sc), list(sc)]
    cm.insert(0, "시장", name)
    CORR.append(cm)
    p("  순위 상관(ae_res5 와): " + ", ".join(f"{k} {cm.loc['ae_res5', k]:.2f}" for k in sc if k != "ae_res5"))
    return out


items = []
for name in names:
    EC.mk_of(name)
    pr = scores(name)
    for k, d in pr.items():
        items += [(f"{k} 주간 상위10", name, d, {"q": 0.1, "freq": "W", "target": "ret"}),
                  (f"{k} 주간 하위10 제외", name, d, {"q": 0.9, "freq": "W", "target": "ret"}),
                  (f"{k} 월간 상위10+버퍼", name, d, {"q": 0.1, "buffer": 0.3, "freq": "M", "target": "ret21"}),
                  (f"{k} 월간 하위10 제외", name, d, {"q": 0.9, "freq": "M", "target": "ret21"})]
    p(f"  {name} 점수 준비 {time.time() - t0:.0f}초")
pd.concat(CORR).to_csv(A.OUT / "1_순위상관.csv", encoding="utf-8-sig")
EC.run("1", items, cost_mults=(1.0,), log=p)
p(f"끝 {time.time() - t0:.0f}초")
