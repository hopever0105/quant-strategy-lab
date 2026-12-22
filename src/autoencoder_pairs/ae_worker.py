# -*- coding: utf-8 -*-
"""
오토인코더 잠재좌표를 기간마다 계산해 work/lat_<tag>_<mode>_F<형성>_s<시드>.pkl 로 저장 (있으면 이어서, 끝난 기간은 건너뜀)
저장: dict(lat={기간시작: 잠재좌표 배열}, rec={기간시작: 복원오차}, univ={기간시작: 종목 목록})
tag: ae(원본 구조), aeorig(원본처럼 tf.random.set_seed 만), demkt(그날 평균 수익 뺀 입력), noise(잡음 0.3)
예: python ae_worker.py panel 2012 252 42 ae
"""
import os
import sys
import pickle
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import ap_lib as A

mode, start, F, seed, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

D = A.load_data(mode, f"{start}-01-01")
p = A.WORK / f"lat_{tag}_{mode}{'' if start == '2012' else start}_F{F}_s{seed}.pkl"
out = pickle.load(open(p, "rb")) if p.exists() else dict(lat={}, rec={}, univ={})
t0 = time.time()
for s in A.starts(D):
    if s in out["lat"]:
        continue
    bx = A.build_x(D, s, F, 252)
    if bx is None:
        continue
    univ, x, form_idx, trade_idx, fr = bx
    if tag == "demkt":
        xr = fr.sub(fr.mean(axis=1), axis=0)
        x = ((xr - xr.mean()) / xr.std()).T.values
    if tag in ("fin", "finonly"):
        # 원본 4-2 와 같은 재무 묶음: 형성 끝 날짜까지 나온 최신 시가총액(log)·PER·PBR·PSR 순위, 수익률 묶음 대비 크기 0.5
        fp = A.WORK / "value_daily.pkl"
        if not fp.exists():
            v = A.sql("SELECT 종목코드, 날짜, 시가총액, PER, PBR, PSR FROM kor_value_daily")
            v["날짜"] = pd.to_datetime(v["날짜"])
            v.sort_values("날짜").to_pickle(fp)
        V = pd.read_pickle(fp)
        if form_idx[-1] < V["날짜"].min() + pd.Timedelta(days=30):
            continue
        snap = V[(V["날짜"] <= form_idx[-1]) & (V["날짜"] >= form_idx[-1] - pd.Timedelta(days=10))].groupby("종목코드").last()
        fin = snap.reindex(univ)[["시가총액", "PER", "PBR", "PSR"]].astype(float)
        fin["시가총액"] = np.log(fin["시가총액"].where(fin["시가총액"] > 0))
        fin = (fin.rank(pct=True) - 0.5).fillna(0.0)
        fz = fin.values / (fin.values.std(0) + 1e-9) * np.sqrt(x.shape[1] / 4) * 0.5
        x = np.hstack([x, fz]) if tag == "fin" else fz
    lat, rec = A.ae_latent(x, seed, noise=0.3 if tag == "noise" else 0.0, full_seed=(tag != "aeorig"))
    out["lat"][s], out["rec"][s], out["univ"][s] = lat, rec, univ
    pickle.dump(out, open(p, "wb"))
    print(f"{tag} {mode}{start} F{F} s{seed} {s.date()} 종목 {len(univ)} 복원오차 {rec:.3f} ({time.time() - t0:.0f}초)", flush=True)
print("끝", p.name, len(out["lat"]))
