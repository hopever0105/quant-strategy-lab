# -*- coding: utf-8 -*-
"""
기간마다 유니버스 안 모든 짝(약 4,950개)의 Engle-Granger 공적분 p값을 미리 계산 -> work/coint_<mode><start>_F<형성>.pkl
저장: {기간시작: (univ 목록, p 행렬[a 행, b 열] = coint(log a, log b) p값)}  (원본 함수와 같은 방향: a를 b에 회귀)
무작위 짝 대조·검정 개수 바꾸기에서 같은 p값을 다시 쓰려고 만듦.
예: python cm_build.py panel 2012 252
"""
import os
import sys
import pickle
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ap_lib as A

_LP = None


def _init(lp):
    global _LP
    _LP = lp


def _one(args):
    from statsmodels.tsa.stattools import coint
    i, j = args
    la, lb = _LP[:, i], _LP[:, j]
    ok = ~np.isnan(la) & ~np.isnan(lb)
    if ok.sum() < 60:
        return i, j, 1.0, 1.0
    try:
        p1 = float(coint(la[ok], lb[ok])[1])
    except Exception:
        p1 = 1.0
    try:
        p2 = float(coint(lb[ok], la[ok])[1])
    except Exception:
        p2 = 1.0
    return i, j, p1, p2


if __name__ == "__main__":
    mode, start, F = sys.argv[1], sys.argv[2], int(sys.argv[3])
    D = A.load_data(mode, f"{start}-01-01")
    p = A.WORK / f"coint_{mode}{'' if start == '2012' else start}_F{F}.pkl"
    out = pickle.load(open(p, "rb")) if p.exists() else {}
    t0 = time.time()
    for s in A.starts(D):
        if s in out:
            continue
        bx = A.build_x(D, s, F, 252)
        if bx is None:
            continue
        univ, x, form_idx, trade_idx, fr = bx
        lp = D["logp"].loc[form_idx, univ].values.astype(float)
        n = len(univ)
        jobs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        M = np.ones((n, n))
        with Pool(7, initializer=_init, initargs=(lp,)) as pool:
            for i, j, p1, p2 in pool.imap_unordered(_one, jobs, chunksize=200):
                M[i, j], M[j, i] = p1, p2
        out[s] = (univ, M)
        pickle.dump(out, open(p, "wb"))
        print(f"{mode}{start} F{F} {s.date()} 종목 {n} 짝 {len(jobs)} p<0.05 비율 {(M[np.triu_indices(n, 1)] < 0.05).mean():.1%} ({time.time() - t0:.0f}초)", flush=True)
    print("끝", p.name, len(out))
