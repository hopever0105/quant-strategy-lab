# -*- coding: utf-8 -*-
"""보완 2: '복원 오차 큰 종목 빼기'가 오토인코더 덕인지 · 비용 줄이기
① 위약 비교 — rev5 에서 날짜마다 상위 3분의 1을 중립(순위 0.5)으로 둘 기준을 바꿈
   rev5_lowerr(복원 오차) / rev5_lowvol(20일 변동성) / rev5_lowabs(|최근 5일 수익|) / rev5_lowerr20(오차 상위 20%만)
   / rev5_lowerr_lowvol(오차·변동성 둘 다 상위 3분의 1 아닌 종목만)
② 복원 오차와 20일 변동성·|5일 수익|의 순위 상관
③ 비용 줄이기: 주간 상위 10% + 상위 30% 안이면 계속 보유(버퍼), 비용 배수 0.4(한국 편도 0.10%·미국 0.04% — 대형주·기관 수준 가정)
출력: results/3_전략.csv·3_분위.csv·3_연도별.csv·3_데이터검사_포트.csv, results/3_오차상관.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["KR", "US"]
EC = A.EC
p = A.p
t0 = time.time()
COR = []


def top3(s):
    return s.rank(pct=True) > 2 / 3


items = []
for name in names:
    EC.mk_of(name)
    meta = A.meta_of(name)[["d", "code", "vol20"]]
    err = pd.read_pickle(A.WORK / f"pred_ae_err_{name}.pkl")[["d", "code", "p"]].rename(columns={"p": "nerr"})
    x = pd.read_pickle(A.WORK / f"pred_rev5_{name}.pkl").merge(err, on=["d", "code"]).merge(meta, on=["d", "code"], how="left")
    x["err"] = -x["nerr"]
    x["abs5"] = x["p"].abs()
    g = x.groupby("d")
    x["rk"] = g["p"].rank(pct=True)
    hi_err = g["err"].transform(top3)
    hi_vol = g["vol20"].transform(top3)
    hi_abs = g["abs5"].transform(top3)
    hi_err20 = g["err"].transform(lambda s: s.rank(pct=True) > 0.8)
    cm = x.groupby("d").apply(lambda h: h[["err", "vol20", "abs5"]].rank().corr().loc["err"]).mean()
    COR.append({"시장": name, "오차-20일 변동성": cm["vol20"], "오차-|5일 수익|": cm["abs5"]})
    p(f"  {name} 순위 상관: 복원 오차-20일 변동성 {cm['vol20']:.2f}, 복원 오차-|5일 수익| {cm['abs5']:.2f}")
    sets = {"rev5_lowerr": hi_err, "rev5_lowvol": hi_vol, "rev5_lowabs": hi_abs, "rev5_lowerr20": hi_err20,
            "rev5_lowerr_lowvol": hi_err | hi_vol}
    base = x[["d", "code", "ret", "ret21", "y", "y21"]].copy()
    for k, mask in sets.items():
        pr = base.copy()
        pr["rk"] = x["rk"].values
        pr["p"] = np.where(mask.values, 0.5, x["rk"].values)
        pd.to_pickle(pr, A.WORK / f"pred_{k}_{name}.pkl")
        items += [(f"{k} 주간 상위10", name, pr, {"q": 0.1, "freq": "W", "target": "ret"}),
                  (f"{k} 주간 상위10+버퍼", name, pr, {"q": 0.1, "buffer": 0.3, "freq": "W", "target": "ret"})]
    p(f"  {name} 준비 {time.time() - t0:.0f}초")
pd.DataFrame(COR).to_csv(A.OUT / "3_오차상관.csv", index=False, encoding="utf-8-sig")
EC.run("3", items, cost_mults=(1.0, 0.4), log=p)
p(f"끝 {time.time() - t0:.0f}초")
