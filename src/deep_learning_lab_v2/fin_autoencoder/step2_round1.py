# -*- coding: utf-8 -*-
"""1-18 2단계(보완 1): 기본 결과를 보고 떠오른 보완점 전부
 ① 시드 3개(0·1·2) 거리 순위 평균 — 4-3 에서 오토인코더 시드마다 짝이 달라졌음
 ② 재무 크기 비중 0.25·0.5·1·2 — 재무가 효과인지, 비중 하나 우연인지
 ③ 재무만 거리(수익률 없이) — 재무 자체가 짝을 고르는 힘이 있는지
 ④ PCA(수익률+재무) — 오토인코더가 필요한지, 재무를 붙이기만 하면 되는지
 ⑤ 무작위 짝 20번 대조(규칙 4개 각각) — 짝 고르기 없이도 나오는 수익
 ⑥ 비용 0.10·0.20·0.40%
출력: results/2_보완1_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import fa_lib as A
from step1_base import diff_test

sys.stdout.reconfigure(encoding="utf-8")
RULES = ["기본", "업종", "공적분", "업종+공적분"]
CFG_A = dict(seeds=[0, 1, 2], fin_sets={"가치": A.FIN_VAL}, fin_w=[0.5],
             methods=["AE(수익률)", "AE(수익률+재무)"], rules=RULES, costs=[0.002])
CFG_B = dict(seeds=[0], fin_sets={"가치": A.FIN_VAL}, fin_w=[0.25, 1.0, 2.0],
             methods=["AE(수익률)", "AE(수익률+재무)", "PCA(수익률)", "PCA(수익률+재무)", "재무만", "상관계수"],
             rules=RULES, costs=[0.001, 0.002, 0.004], random_n=20)

if __name__ == "__main__":
    t0 = time.time()
    D = A.load()
    st = [s.date() for s in A.starts(D)]
    out = {}
    for nm, cfg in [("A_시드3", CFG_A), ("B_격자", CFG_B)]:
        A.p(f"=== {nm}")
        res, per, trs, plog, cov = A.run_grid(D, cfg, verbose=False)
        keys = [k for k in res if not k[0].startswith("무작위")]
        tab = A.table(D, res, per, trs, keys)
        # 무작위: 20번 각각 성과 → 분포
        rnd = []
        for rule in RULES:
            for cost in cfg["costs"]:
                ks = [k for k in res if k[0].startswith("무작위") and k[1] == rule and k[4] == cost]
                if not ks:
                    continue
                shs = [A.stats(A.cat(res[k]))["샤프"] for k in ks]
                pm = np.mean([per[k] for k in ks], axis=0)
                rnd.append({"규칙": rule, "비용": cost, "샤프 평균": np.mean(shs), "샤프 상위5%": np.quantile(shs, 0.95),
                            "샤프 하위5%": np.quantile(shs, 0.05), "기간평균": pm.mean()})
                per[("무작위평균", rule, 2.0, 4.0, cost)] = list(pm)
        rnd = pd.DataFrame(rnd)
        pertab = pd.DataFrame({" · ".join(map(str, k)): v for k, v in per.items() if not k[0].startswith("무작위#")}, index=st)
        tab.to_csv(A.OUT / f"2_보완1_{nm}_표.csv", encoding="utf-8-sig")
        pertab.to_csv(A.OUT / f"2_보완1_{nm}_기간별.csv", encoding="utf-8-sig")
        if len(rnd):
            rnd.to_csv(A.OUT / f"2_보완1_{nm}_무작위.csv", index=False, encoding="utf-8-sig")
        plog.to_csv(A.OUT / f"2_보완1_{nm}_짝.csv", index=False, encoding="utf-8-sig")
        out[nm] = (tab, per, rnd)
        A.p(A.md(tab[["CAGR", "샤프", "기간 t", "플러스 기간", "매매 수", "손절 비율", "알파 t"]], pct=A.PCT))
        if len(rnd):
            A.p(A.md(rnd.set_index("규칙"), digits=3))
        # 차이 검정: 재무 넣은 것 − 수익률만 (같은 규칙·비용)
        fk = [k for k in per if k[0].startswith(("AE(수익률+", "PCA(수익률+", "재무만"))]
        base = [("AE(수익률)" if not k[0].startswith("PCA") else "PCA(수익률)",) + k[1:] for k in fk]
        ok = [(a, b) for a, b in zip(fk, base) if b in per]
        dt = diff_test(per, [a for a, _ in ok], [b for _, b in ok], st)
        dt.index = [f"{a[0]} − {b[0]} · {a[1]} · 비용{a[4]}" for a, b in ok]
        dt.to_csv(A.OUT / f"2_보완1_{nm}_차이검정.csv", encoding="utf-8-sig")
        A.p(A.md(dt[[c for c in dt.columns]], pct=("기간 평균 차",)))
        A.touch_queue(f"2단계: 보완1 {nm} 끝")
    A.p(f"끝 {time.time() - t0:.0f}초")
