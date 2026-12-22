# -*- coding: utf-8 -*-
"""4회차(보완 3) + 검증 구간 한 번:
  h) 선형(보완2 유지) + LightGBM(보완 유지) 순위 반반 섞기 — 두 모델이 다른 정보를 쓰는지
  i) LightGBM: LightGBM판 시장 특징 3개 + 시드 3개 평균 예측(tree_mkt_avg) — 선형 교차항이 효과 있었으니 트리에도 국면 정보를
그다음 최종 설정(선형·LightGBM·섞기 중 학습 샤프 기준 유지된 것)마다 학습(2005~2018)·검증(2019~2026-10) 샤프, 비용 2배, 연도별 수익.
출력: results/4_시도.csv·4_최종.csv·4_연도별.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import lv_lib as A
from step2_r1 import run, TRY, TR1

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
BUF = {"KR": 0.2, "US": None}
FIN, YR = [], []


def seg_sharpe(r, rf, a, b):
    rs = r[(r.index >= a) & (r.index < b)]
    ex = rs - rf.reindex(rs.index).fillna(0)
    return ex.mean() / ex.std() * np.sqrt(252), (1 + rs).prod() ** (252 / len(rs)) - 1


def mix(a, b):
    m = a.merge(b[["d", "code", "p"]].rename(columns={"p": "pb"}), on=["d", "code"])
    m["p"] = m.groupby("d")["p"].rank(pct=True) + m.groupby("d")["pb"].rank(pct=True)
    return m[["d", "code", "ret", "rk", "t1", "p"]]


if __name__ == "__main__":
    TRY.clear()
    for name in ["KR", "US"]:
        mk = M.market(name)
        bf = BUF[name]
        lin = pd.read_pickle(A.WORK / f"pred_{name}_lin_r2.pkl")
        tree = A.restrict(A.tree_pred(name, "reg_all"), lin)
        lin = A.restrict(lin, tree)
        ew = CB.ew_ret(mk, CB.month_points(lin)["d"].min())
        bl = run(mk, lin, ew, "선형", "보완2 유지", buffer=bf)
        bt = run(mk, tree, ew, "LightGBM", "보완2 유지", buffer=bf)
        tm = A.restrict(A.restrict(A.tree_mkt_avg(name), tree), lin)
        s = run(mk, tm, ew, "LightGBM", "i 시장특징+시드3", buffer=bf)
        tfin, tname = (tm, "LightGBM 시장특징+시드3") if s - bt >= 0.05 else (tree, "LightGBM reg_all")
        bt = max(bt, s) if s - bt >= 0.05 else bt
        mx = A.restrict(mix(lin, tfin), lin)
        sm = run(mk, mx, ew, "섞기", "h 선형+LightGBM 반반", buffer=bf)
        p(f"{name} 섞기 vs 둘 중 나은 쪽 학습샤프 {sm:.3f} vs {max(bl, bt):.3f} → {'유지' if sm - max(bl, bt) >= 0.05 else '버림'}")
        finals = [("선형 최종", lin), (tname, tfin), ("선형+LightGBM 반반", mx)]
        for tag, pr in finals:
            met, res, _, _ = T.strat(mk, pr, ew, tag, buffer=bf)
            met2, _, _, _ = T.strat(mk, pr, ew, tag, buffer=bf, cost_mult=2.0)
            r = res["ret"]
            s_tr, c_tr = seg_sharpe(r, mk["rf"], "2005-01-01", TR1)
            s_te, c_te = seg_sharpe(r, mk["rf"], TR1, "2027-01-01")
            rte = r[r.index >= TR1]
            ete = ew.reindex(rte.index).fillna(0)
            a_te, t_te = A.L.alpha_vs(rte, ete, mk["rf"])
            ewy = ew.groupby(ew.index.year).apply(lambda x: (1 + x).prod() - 1)
            ry = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)
            win = int((ry.loc[2005:] > ewy.reindex(ry.loc[2005:].index)).sum())
            FIN.append(dict(시장=name, 설정=tag, 연수익=met["연수익(CAGR)"], 샤프=met["샤프"], 낙폭=met["최대낙폭"],
                            EW대비=met["동일가중 대비 알파"], EW대비t=met["동일가중 대비 t"], 회전=met["연 회전율(편도)"],
                            비용2배연=met2["연수익(CAGR)"], 롱숏월=met["롱숏 월(비용 전)"], 롱숏t=met["롱숏 t"], IC=met["월 IC"],
                            학습샤프=s_tr, 학습연=c_tr, 검증샤프=s_te, 검증연=c_te, 검증EW대비=a_te, 검증EW대비t=t_te,
                            EW이긴해=f"{win}/{len(ry.loc[2005:])}"))
            for y, v in ry.loc[2005:].items():
                YR.append(dict(시장=name, 설정=tag, 연도=y, 수익=v, 동일가중=ewy.get(y, np.nan)))
            p(f"  {name} {tag:22s} 전체 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} EW대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) "
              f"비용2배 {met2['연수익(CAGR)']:.1%} | 학습 {s_tr:.2f} → 검증 {s_te:.2f} (검증 EW대비 {a_te:+.1%}, t {t_te:.2f}) 이긴해 {win}")
        ewm = E.metrics(ew, mk["rf"], bench=mk["bench"], name="동일가중")
        s_te, _ = seg_sharpe(ew, mk["rf"], TR1, "2027-01-01")
        p(f"  {name} 동일가중 연 {ewm['연수익(CAGR)']:.1%} 샤프 {ewm['샤프']:.2f} 검증샤프 {s_te:.2f}")
        pd.DataFrame(TRY).to_csv(A.OUT / "4_시도.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(FIN).to_csv(A.OUT / "4_최종.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(YR).to_csv(A.OUT / "4_연도별.csv", index=False, encoding="utf-8-sig")
    p(f"끝 {time.time() - t0:.0f}초")
