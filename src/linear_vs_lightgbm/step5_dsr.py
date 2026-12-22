# -*- coding: utf-8 -*-
"""깎은 샤프(디플레이티드, lstm_stable/lib.deflated_sharpe 와 같은 식): 시장마다 시도 13개(선형 7·LightGBM 5·섞기 1)의 학습 샤프 분산 사용.
수익은 전체 기간 일간 초과수익. 출력: results/5_깎은샤프.csv"""
import sys

import numpy as np
import pandas as pd

import lv_lib as A
from step4_r3 import BUF, mix

sys.path.insert(0, str(A.STRAT / "lstm_stable"))
from lib import deflated_sharpe  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
M, CB, T = A.M, A.CB, A.T
tries = pd.concat([pd.read_csv(A.OUT / f"{i}_시도.csv") for i in (2, 3, 4)])
tries = tries[~tries["시도"].str.startswith("==") & ~tries["시도"].str.contains("유지")]
rows = []
for name in ["KR", "US"]:
    mk = M.market(name)
    tr = tries[tries["시장"] == name].drop_duplicates(["모델", "시도"])
    n = len(tr) + 2  # + 선형·LightGBM 기본(2_시도 의 '기본' 줄 포함 여부 확인용)
    n = len(tr)
    srd = tr["학습샤프"].values / np.sqrt(252)
    lin = pd.read_pickle(A.WORK / f"pred_{name}_lin_r2.pkl")
    tree = A.restrict(A.tree_pred(name, "reg_all"), lin)
    lin = A.restrict(lin, tree)
    tm = A.restrict(A.restrict(A.tree_mkt_avg(name), tree), lin)
    ew = CB.ew_ret(mk, CB.month_points(lin)["d"].min())
    for tag, pr in [("선형 최종", lin), ("LightGBM 시장특징+시드3", tm), ("선형+LightGBM 반반", A.restrict(mix(lin, tm), lin))]:
        _, res, _, _ = T.strat(mk, pr, ew, tag, buffer=BUF[name])
        r = res["ret"]
        ex = (r - mk["rf"].reindex(r.index).fillna(0)).loc["2005-01-01":]
        pr_, sr0, dsr = deflated_sharpe(ex, srd, n)
        sh = ex.mean() / ex.std() * np.sqrt(252)
        rows.append(dict(시장=name, 설정=tag, 시도수=n, 원래샤프=sh, 깎는기준=sr0, 깎은샤프=dsr, 확률=pr_))
        print(f"{name} {tag:22s} 시도 {n} 원래 {sh:.2f} 기준 {sr0:.2f} 깎은 {dsr:.2f} 확률 {pr_:.2f}")
pd.DataFrame(rows).to_csv(A.OUT / "5_깎은샤프.csv", index=False, encoding="utf-8-sig")
