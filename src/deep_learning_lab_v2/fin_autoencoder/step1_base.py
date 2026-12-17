# -*- coding: utf-8 -*-
"""1-18 1단계(기본): 4-2 재무 비교를 DART 재무로 24개 기간에 다시.
설정은 4-2 와 같음: 형성 252, 진입 z 2, 손절 z 4, 한쪽 비용 0.20%, 재무 = 시총·이익/시총·자본/시총·매출/시총 순위, 크기 비중 0.5, 시드 0.
비교: AE(수익률) vs AE(수익률+재무) vs PCA(수익률) vs 상관계수, 규칙 4개.
출력: results/1_기본_표.csv · 1_기본_기간별.csv · 1_기본_짝.csv · 1_기본_차이검정.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import fa_lib as A

sys.stdout.reconfigure(encoding="utf-8")
TAG = sys.argv[1] if len(sys.argv) > 1 else "1_기본"
CFG = dict(F=252, mkt_remove=False, seeds=[0], fin_sets={"가치": A.FIN_VAL}, fin_w=[0.5],
           methods=["AE(수익률)", "AE(수익률+재무)", "PCA(수익률)", "상관계수"],
           rules=["기본", "업종", "공적분", "업종+공적분"], entries=[2.0], stops=[4.0], costs=[0.002], random_n=0)


def diff_test(per, keys_a, keys_b, starts):
    rows = []
    for ka, kb in zip(keys_a, keys_b):
        a, b = np.array(per[ka]), np.array(per[kb])
        d = a - b
        rows.append({"비교": f"{ka[0]} − {kb[0]} · {ka[1]}", "기간 평균 차": d.mean(),
                     "차이 t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan,
                     "이긴 기간": int((d > 0).sum()), "기간수": len(d)})
    return pd.DataFrame(rows).set_index("비교")


if __name__ == "__main__":
    t0 = time.time()
    D = A.load()
    res, per, trs, plog, cov = A.run_grid(D, CFG)
    tab = A.table(D, res, per, trs)
    st = [s.date() for s in A.starts(D)]
    pertab = pd.DataFrame({" · ".join(map(str, k)): v for k, v in per.items()}, index=st)
    rules = CFG["rules"]
    fk = [k for k in res if k[0].startswith("AE(수익률+")]
    dt = diff_test(per, fk, [("AE(수익률)",) + k[1:] for k in fk], st)
    tab.to_csv(A.OUT / f"{TAG}_표.csv", encoding="utf-8-sig")
    pertab.to_csv(A.OUT / f"{TAG}_기간별.csv", encoding="utf-8-sig")
    plog.to_csv(A.OUT / f"{TAG}_짝.csv", index=False, encoding="utf-8-sig")
    dt.to_csv(A.OUT / f"{TAG}_차이검정.csv", encoding="utf-8-sig")
    q = plog.groupby(["방법", "규칙"]).agg(짝수=("A", "size"), 같은업종=("같은업종", "mean"), 형성상관=("형성상관", "mean"), 공적분p=("공적분p", "mean"))
    q.to_csv(A.OUT / f"{TAG}_짝의질.csv", encoding="utf-8-sig")
    A.p(A.md(tab[["CAGR", "샤프", "MDD", "기간 t", "플러스 기간", "매매 수", "승률", "손절 비율", "알파 t", "시장 베타"]], pct=A.PCT))
    A.p(A.md(dt, pct=("기간 평균 차",)))
    A.p(f"끝 {time.time() - t0:.0f}초")
