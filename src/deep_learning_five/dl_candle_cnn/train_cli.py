# -*- coding: utf-8 -*-
"""보완 회차 학습 공용 실행기: python train_cli.py <시장> <태그> [키=값 ...]
키: y(목표 열: y / y21), t1(t1 / t1_21), seeds(0,1,2), ch(16,32,64), max_train, epochs, lr, batch, starts(2005,2010,...)
예: python train_cli.py KR r1_s3 seeds=0,1,2 ch=16,32,64 max_train=150000 epochs=3
출력: work/pred_<태그>_<시장>.pkl (cc_lib.run_wf 캐시)
"""
import sys
import time

import cc_lib as C

sys.stdout.reconfigure(encoding="utf-8")
name, tag = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:])
seeds = tuple(int(x) for x in kv.get("seeds", "0").split(","))
ch = tuple(int(x) for x in kv.get("ch", "32,64,128").split(","))
starts = tuple(int(x) for x in kv.get("starts", "2005,2008,2011,2014,2017,2020,2023").split(","))
t0 = time.time()
mk = C.market(name)
meta, X = C.samples(mk)
fn = C.WORK / f"pred_{tag}_{name}.pkl"
if fn.exists():
    C.p(f"이미 있음 {fn.name}")
    sys.exit(0)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ycol, t1col = kv.get("y", "y"), kv.get("t1", "t1")
pred = np.full(len(meta), np.nan)
blocks = C.wf_blocks(meta, starts=starts, t1col=t1col, cidx=mk["C"].index)
for tr, te, a in blocks:
    part = C.WORK / f"part_{tag}_{name}_{a}.npy"           # 블록마다 저장 → 끊겨도 이어받기
    if part.exists():
        pred[te] = np.load(part)
        C.p(f"  [{tag}] 블록 {a} 이어받음")
        continue
    ps = []
    for s in seeds:
        t1_ = time.time()
        C.p(f"  [{tag}] {name} 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, 시드 {s}")
        ps.append(C.fit_predict(X, meta, tr, te, ycol=ycol, seed=s, epochs=int(kv.get("epochs", 3)),
                                max_train=int(kv.get("max_train", 150000)), lr=float(kv.get("lr", 1e-4)),
                                batch=int(kv.get("batch", 256)), ch=ch))
        C.p(f"    {time.time() - t1_:.0f}초")
    pe = np.mean(ps, 0)
    np.save(part, pe)
    pred[te] = pe
out = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
out["p"] = pred
out = out[out["p"].notna()].reset_index(drop=True)
pd.to_pickle(out, fn)
C.p(f"{name} {tag} 끝: 예측 {len(out):,}, {time.time() - t0:.0f}초")
