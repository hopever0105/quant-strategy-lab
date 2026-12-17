# -*- coding: utf-8 -*-
"""1회차: 기본 규칙(k=2, 중심선 회복 청산, 최대 10일, 20자리) 한국·미국 + 데이터 검사 + 횡단면 검사"""
import pandas as pd

import bb_lib as B

rows, chk, xs, yr = [], {}, [], {}
for name in ["KR", "US"]:
    mk = B.market(name)
    z, up = B.features(mk)
    pd.to_pickle((z, up), B.WORK / f"feat_{name}.pkl")
    base = B.run(mk, z, up)
    pd.to_pickle(base, B.WORK / f"base_{name}.pkl")
    rows.append(B.summarize(mk, base, f"{name} 기본(200일선 위, k=2)"))
    nt = B.run(mk, z, up, use_trend=False)
    rows.append(B.summarize(mk, nt, f"{name} 200일선 조건 없음"))
    rnd = B.random_entries(mk, z, up, n_seed=3)
    rows.append(B.E.metrics(rnd, mk["rf"], bench=mk["bench"], name=f"{name} 무작위 진입(3회 평균)"))
    bh = mk["bench"].loc[base["ret"].index]
    rows.append(B.E.metrics(bh, mk["rf"], bench=mk["bench"], name=f"{name} {mk['bench_name']}"))
    chk[name] = B.data_check(mk, base)
    yr[f"{name} 기본"] = base["ret"]
    yr[f"{name} {mk['bench_name']}"] = bh
    for cond in [True, False]:
        sp, ic, tv = B.xs_test(mk, z, up, cond=cond)
        st = B.xs_stats(sp, ic, cost_bps=25 if name == "KR" else 10, turn=tv)
        st["구분"] = f"{name} 횡단면 −z {'200일선 위만' if cond else '전체'}"
        xs.append(st)
    print(name, "끝", flush=True)

pd.DataFrame(rows).to_csv(B.OUT / "1_요약.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(chk).to_csv(B.OUT / "1_데이터검사.csv", encoding="utf-8-sig")
pd.DataFrame(xs).set_index("구분").to_csv(B.OUT / "1_횡단면.csv", encoding="utf-8-sig")
B.E.yearly(yr).to_csv(B.OUT / "1_연도별.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).round(3).to_string())
print(pd.DataFrame(xs).round(3).to_string())
print(pd.DataFrame(chk).to_string())
