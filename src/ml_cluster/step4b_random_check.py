# -*- coding: utf-8 -*-
"""4단계 보완 3 추가 점검(1-6) — 무작위 20% 제외 대조가 역변동성보다 일관되게 낮은 이유 확인
 ① 달마다 새로 뽑는 무작위 제외(보완 3 그대로)의 회전율과, 비용 0 에서의 역변동성 대비 차이
 ② 종목마다 고정된 무작위 값(종목 코드 해시, 달마다 안 바뀜)으로 20% 제외 → 회전율이 외톨이 제외와 비슷한 공정한 대조
 ③ 외톨이 20% 제외 + 역변동성도 비용 0 에서 역변동성 대비 차이
출력: results/4b_무작위점검.csv
"""
import sys
import time
import zlib

import numpy as np
import pandas as pd

import cl_lib as C

sys.stdout.reconfigure(encoding="utf-8")
M, L = C.M, C.L
p = C.p
t0 = time.time()
ROWS = []
for name in ["KR", "US"]:
    mk = M.market(name)
    pp = L.dm_prep(mk, mk["C"].ffill())
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    pp["uni"] = {t: u for t, u in pp["uni"].items() if t in ctA}
    ew_base = L.ew_uni(mk, pp)["ret"]
    rnd_m = {s: {} for s in range(5)}
    rnd_f = {s: {} for s in range(5)}
    for t, tb in ctA.items():
        idx = pd.Index(tb.index, name="code")
        for s in range(5):
            rng = np.random.default_rng(1000 * s + t.month + t.year)
            rnd_m[s][t] = pd.DataFrame({"avg_corr": rng.random(len(idx))}, index=idx)
            rnd_f[s][t] = pd.DataFrame({"avg_corr": [zlib.crc32(f"{s}_{c}".encode()) / 2 ** 32 for c in idx]}, index=idx)
    out = {}
    for cm in [1.0, 0.0]:
        rows, r_, _ = C.run_alloc(mk, pp, ["iv"], ctA, ew_base, cost_mult=cm, tagp=f"c{cm}_", log=None)
        out[("iv", cm)] = (rows[0], r_[f"c{cm}_iv"])
        rows, r_, _ = C.run_alloc(mk, pp, ["iv"], ctA, ew_base, cost_mult=cm, excl=0.2, ctab_excl=ctA, tagp=f"c{cm}_out_", log=None)
        out[("out", cm)] = (rows[0], r_[f"c{cm}_out_iv"])
        for s in range(5):
            for lab, tab in [("rm", rnd_m), ("rf", rnd_f)]:
                rows, r_, _ = C.run_alloc(mk, pp, ["iv"], ctA, ew_base, cost_mult=cm, excl=0.2, ctab_excl=tab[s], tagp=f"c{cm}_{lab}{s}_", log=None)
                out[(f"{lab}{s}", cm)] = (rows[0], list(r_.values())[0])
    for (key, cm), (met, r) in out.items():
        dm, dt = L.diff_test(r, out[("iv", cm)][1])
        ROWS.append({"시장": name, "설정": key, "비용 배수": cm, "연수익": met["연수익(CAGR)"], "연 회전율(편도)": met.get("연 회전율(편도)"),
                     "동일가중 대비 t": met["동일가중 대비 t"], "역변동성 대비 연 차이": dm, "역변동성 대비 t": dt})
    d = pd.DataFrame([r for r in ROWS if r["시장"] == name])
    for cm in [1.0, 0.0]:
        g = d[d["비용 배수"] == cm]
        for lab, nm_ in [("iv", "역변동성"), ("out", "외톨이 20% 제외")]:
            r = g[g["설정"] == lab].iloc[0]
            p(f"{name} 비용x{cm:.0f} {nm_}: 연 {r['연수익']:.2%} 회전 {r['연 회전율(편도)']:.2f} iv대비 {r['역변동성 대비 연 차이']:+.2%}(t {r['역변동성 대비 t']:.2f})")
        for lab, nm_ in [("rm", "달마다 무작위"), ("rf", "고정 무작위")]:
            gg = g[g["설정"].str.startswith(lab)]
            p(f"{name} 비용x{cm:.0f} {nm_} 5번: 연 평균 {gg['연수익'].mean():.2%} 회전 평균 {gg['연 회전율(편도)'].mean():.2f} "
              f"iv대비 평균 {gg['역변동성 대비 연 차이'].mean():+.2%} t 평균 {gg['역변동성 대비 t'].mean():.2f} 최대 {gg['역변동성 대비 t'].max():.2f}")
    pd.DataFrame(ROWS).to_csv(C.OUT / "4b_무작위점검.csv", index=False, encoding="utf-8-sig")
    p(f"  {name} 끝 {time.time() - t0:.0f}초")
