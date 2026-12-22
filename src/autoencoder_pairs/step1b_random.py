# -*- coding: utf-8 -*-
"""
보완 1-D: 무작위 짝 대조. 거리 행렬 대신 무작위 순서로 짝을 훑되 같은 규칙(업종·공적분 p<0.05, 가까운 순 대신 무작위 순 60개까지)을 통과한 짝 10개.
200번 반복 -> 오토인코더·PCA·상관계수 실제 성과가 무작위 분포의 몇 % 위치인지. (형성 252, 진입 2, 손절 4/없음, 다음 날 체결, 비용 0.2%)
'거리로 고르는 것' 자체가 더하는 게 있는지, 아니면 공적분 필터만으로 같은 성과가 나는지 확인.
예: python step1b_random.py [반복수=200] [형성=252] [자료=panel] [시작=2012]
"""
import os
import sys
import pickle
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import ap_lib as A

NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
F = int(sys.argv[2]) if len(sys.argv) > 2 else 252
MODE = sys.argv[3] if len(sys.argv) > 3 else "panel"
START = sys.argv[4] if len(sys.argv) > 4 else "2012"
SEC = sys.argv[5] if len(sys.argv) > 5 else "wics"
G2 = [(2.0, 4.0), (2.0, None)]
_D, _CO = None, None


def _init():
    global _D, _CO
    _D = A.load_data(MODE, f"{START}-01-01")
    _CO = A.Coint(_D)
    pth = A.WORK / f"coint_{MODE}{'' if START == '2012' else START}_F{F}.pkl"
    if pth.exists():
        _CO.preload(_D, pth, F)


def _rep(rep):
    def rnd(univ, x, s, FF):
        rng = np.random.default_rng(rep * 100003 + int(s.strftime("%Y%m%d")))
        m = rng.random((len(univ), len(univ)))
        return (m + m.T) / 2
    r_, t_, _ = A.run(_D, {}, forms=(F,), methods=["무작위"], grid=G2, delay=1, fix_last=True, CO=_CO,
                      extra_dist={"무작위": rnd}, keep_pairs=False, sector=_D["sec_krx"] if SEC == "krx" else _D["sec_wics"])
    out = []
    for k, v in r_.items():
        st = A.perf(v)
        ts = A.trade_stats(t_.get(k, []))
        yr = v.groupby(v.index.year).apply(lambda x: (1 + x).prod() - 1)
        pre = v[v.index < "2013-01-01"]
        out.append(dict(반복=rep, 규칙=k[2], 샤프_2013전=A.perf(pre)["샤프"] if len(pre) > 50 else np.nan, 샤프_2013후=A.perf(v[v.index >= "2013-01-01"])["샤프"], 손절="없음" if k[4] is None else k[4], 샤프=st["샤프"], CAGR=st["CAGR"],
                        회평균=ts.get("회평균", np.nan), 매매수=ts.get("매매수", 0)))
    return out


if __name__ == "__main__":
    tag = f"{MODE}{'' if START == '2012' else START}_F{F}" + ("" if SEC == "wics" else "_krx")
    fn = A.RES / f"1_D_무작위짝_{tag}.csv"
    with Pool(6, initializer=_init) as pool:
        rows = [r for lst in pool.imap_unordered(_rep, range(NREP)) for r in lst]
    df = pd.DataFrame(rows)
    df.to_csv(fn, encoding="utf-8-sig", index=False)
    print(df.groupby(["규칙", "손절"])["샤프"].describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())
