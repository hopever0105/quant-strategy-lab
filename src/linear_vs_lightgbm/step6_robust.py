# -*- coding: utf-8 -*-
"""수익 원천·강건성(최종 설정, 새 시도 아님 — 시도 수에 안 셈):
요인 회귀(cv_bt.factors·freg, MLP판 과 같은 방식), 지수 200일선 위/아래 국면별 연수익·동일가중 대비, 앞/뒤 절반(2005~2015/2016~), 2025 제외,
무작위 진입 대조(같은 표본·같은 버퍼, 무작위 점수 30회).
출력: results/6_요인회귀.csv·6_강건성.csv·6_무작위.csv"""
import sys

import numpy as np
import pandas as pd

import lv_lib as A
from step4_r3 import BUF, mix

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
CB.us_factors.__globals__["QUANT"] = A.STRAT.parent.parent / "quant"   # MLP판 과 같은 경로 우회(공용코드_버그기록 2026-12-03)
FR, RB, RN = [], [], []


def ann(r):
    return (1 + r).prod() ** (252 / max(len(r), 1)) - 1


for name in ["KR", "US"]:
    mk = M.market(name)
    bf = BUF[name]
    lin = pd.read_pickle(A.WORK / f"pred_{name}_lin_r2.pkl")
    tree = A.restrict(A.tree_pred(name, "reg_all"), lin)
    lin = A.restrict(lin, tree)
    tm = A.restrict(A.restrict(A.tree_mkt_avg(name), tree), lin)
    ew = CB.ew_ret(mk, CB.month_points(lin)["d"].min())
    f, cols = CB.factors(mk)
    ix = mk["idx"].astype("float64")
    above = (ix / ix.rolling(200, min_periods=200).mean() - 1 > 0).shift(1).fillna(False)
    for tag, pr in [("선형 최종", lin), ("LightGBM 시장특징+시드3", tm)]:
        _, res, _, _ = T.strat(mk, pr, ew, tag, buffer=bf)
        r = res["ret"].loc["2005-01-01":]
        fr = CB.freg(r, f, cols)
        fr.update({"시장": name, "설정": tag})
        FR.append(fr)
        p(f"{name} {tag:20s} 요인 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R² {fr['R2']:.2f} " + ", ".join(f"{c} {fr[c]:+.2f}" for c in cols))
        e = ew.reindex(r.index).fillna(0)
        ab = above.reindex(r.index).fillna(False)
        segs = {"200일선 위": ab, "200일선 아래": ~ab,
                "앞 2005~2015": r.index < "2016-01-01", "뒤 2016~": r.index >= "2016-01-01",
                "2025 제외": r.index.year != 2025}
        out = []
        for sg, m in segs.items():
            m = np.asarray(m)
            a, t = A.L.alpha_vs(r[m], e[m], mk["rf"])
            RB.append(dict(시장=name, 설정=tag, 구간=sg, 연수익=ann(r[m]), 동일가중연=ann(e[m]), 초과=a, t=t))
            out.append(f"{sg} {ann(r[m]):.1%}/{ann(e[m]):.1%}(t {t:.1f})")
        p("   " + " · ".join(out))
    # 무작위 대조
    rs = np.random.default_rng(0)
    sh = []
    for i in range(30):
        rp = lin.copy()
        rp["p"] = rs.random(len(rp))
        met, _, _, _ = T.strat(mk, rp, ew, "무작위", buffer=bf)
        sh.append(met["샤프"])
    RN.append(dict(시장=name, 무작위샤프평균=np.mean(sh), 무작위샤프95=np.percentile(sh, 95), 무작위샤프최대=np.max(sh)))
    p(f"{name} 무작위 30회 샤프 평균 {np.mean(sh):.2f}, 95% {np.percentile(sh, 95):.2f}, 최대 {np.max(sh):.2f}")
    pd.DataFrame(FR).to_csv(A.OUT / "6_요인회귀.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(RB).to_csv(A.OUT / "6_강건성.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(RN).to_csv(A.OUT / "6_무작위.csv", index=False, encoding="utf-8-sig")
