# -*- coding: utf-8 -*-
"""1-18 3단계(보완 2): 보완 1 결과를 보고 떠오른 보완점 전부
 ① 시장 움직임 뺀 수익률을 입력(4-3 보완과 같음) — 시장 요인이 거리를 지배해 재무 효과를 가리는지
 ② 재무 질 특성 추가: 가치 4개 + ROE·영업이익률·부채비율·영업현금흐름/자산 = 8개
 ③ 매매 기준: 진입 1.5·2 × 손절 4·없음 (4-2 격자 최고가 손절 없음)
 ④ 형성 126일
 ⑤ 기간 나눠 보기: 앞 절반(2015~2020)·뒤 절반(2021~2026), 코스피 200일선 위/아래(기간 시작 전날)
시드는 보완 1 결론대로 SEEDS.
출력: results/3_보완2_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import fa_lib as A
from step1_base import diff_test

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]
W = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
RULES = ["기본", "업종", "공적분", "업종+공적분"]
CFGS = {
    "A_시장제거": dict(seeds=SEEDS, mkt_remove=True, fin_sets={"가치": A.FIN_VAL}, fin_w=[W],
                    methods=["AE(수익률)", "AE(수익률+재무)"], rules=RULES),
    "B_가치질": dict(seeds=SEEDS, fin_sets={"가치질": A.FIN_VAL + A.FIN_QUAL}, fin_w=[W],
                   methods=["AE(수익률)", "AE(수익률+재무)", "재무만"], rules=RULES, entries=[2.0, 1.5], stops=[4.0, None], random_n=20),
    "C_형성126": dict(seeds=SEEDS, F=126, fin_sets={"가치": A.FIN_VAL}, fin_w=[W],
                    methods=["AE(수익률)", "AE(수익률+재무)"], rules=RULES),
}


def split_tab(per, st, D):
    """기간별 수익으로 앞/뒤 절반·200일선 국면 나눠 평균·t"""
    idx = D["c"]["idx"]
    ma = idx.rolling(200).mean()
    up = []
    for s in st:
        k = idx.index.searchsorted(pd.Timestamp(s)) - 1
        up.append(bool(idx.iloc[k] > ma.iloc[k]))
    up = np.array(up)
    yr = np.array([pd.Timestamp(s).year for s in st])
    rows = []
    for k, v in per.items():
        v = np.array(v)
        row = {"키": " · ".join(map(str, k))}
        for nm, m in [("앞 2015~2020", yr <= 2020), ("뒤 2021~2026", yr >= 2021), ("200일선 위", up), ("200일선 아래", ~up)]:
            row[f"{nm} 평균"] = v[m].mean()
            row[f"{nm} n"] = int(m.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("키"), up


if __name__ == "__main__":
    t0 = time.time()
    D = A.load()
    st = [s.date() for s in A.starts(D)]
    for nm, cfg in CFGS.items():
        A.p(f"=== {nm}")
        res, per, trs, plog, cov = A.run_grid(D, cfg, verbose=False)
        keys = [k for k in res if not k[0].startswith("무작위")]
        tab = A.table(D, res, per, trs, keys)
        rnd = []
        for k0 in sorted({k[1:] for k in res if k[0].startswith("무작위")}, key=str):
            ks = [k for k in res if k[0].startswith("무작위") and k[1:] == k0]
            shs = [A.stats(A.cat(res[k]))["샤프"] for k in ks]
            rnd.append({"규칙·진입·손절·비용": " · ".join(map(str, k0)), "샤프 평균": np.mean(shs), "샤프 상위5%": np.quantile(shs, 0.95)})
            per[("무작위평균",) + k0] = list(np.mean([per[k] for k in ks], axis=0))
        for k in [k for k in per if k[0].startswith("무작위#")]:
            del per[k]
        if rnd:
            pd.DataFrame(rnd).to_csv(A.OUT / f"3_보완2_{nm}_무작위.csv", index=False, encoding="utf-8-sig")
            A.p(A.md(pd.DataFrame(rnd).set_index("규칙·진입·손절·비용"), digits=3))
        pertab = pd.DataFrame({" · ".join(map(str, k)): v for k, v in per.items()}, index=st)
        fk = [k for k in per if k[0].startswith("AE(수익률+")]
        dt = diff_test(per, fk, [("AE(수익률)",) + k[1:] for k in fk], st)
        dt.index = [f"{a[0]} − AE(수익률) · {a[1]} · 진입{a[2]} · 손절{a[3]}" for a in fk]
        sp, up = split_tab(per, st, D)
        tab.to_csv(A.OUT / f"3_보완2_{nm}_표.csv", encoding="utf-8-sig")
        pertab.to_csv(A.OUT / f"3_보완2_{nm}_기간별.csv", encoding="utf-8-sig")
        dt.to_csv(A.OUT / f"3_보완2_{nm}_차이검정.csv", encoding="utf-8-sig")
        sp.to_csv(A.OUT / f"3_보완2_{nm}_나눠보기.csv", encoding="utf-8-sig")
        plog.to_csv(A.OUT / f"3_보완2_{nm}_짝.csv", index=False, encoding="utf-8-sig")
        A.p(A.md(tab[["CAGR", "샤프", "기간 t", "매매 수", "손절 비율", "알파 t"]], pct=A.PCT))
        A.p(A.md(dt, pct=("기간 평균 차",)))
        A.touch_queue(f"3단계: 보완2 {nm} 끝")
    A.p(f"200일선 위 기간 수: {int(up.sum())}/{len(up)}")
    A.p(f"끝 {time.time() - t0:.0f}초")
