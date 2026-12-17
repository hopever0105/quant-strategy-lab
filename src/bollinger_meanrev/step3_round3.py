# -*- coding: utf-8 -*-
"""3회차: 2회차 보완점 전부 반영
① 공정한 무작위 대조: 무작위는 항상 20자리를 다 채워 투자 비중이 달랐음 → 건당 평균 수익(비용 전)으로 비교
② 시장별 최선 후보(한국 k=2.5+시장 국면, 미국 최대 20일 보유)를 앞/뒤 절반·2025 이후 제외로 나눠 보기
③ 비용 2배
④ 단기 과매도 추가 조건: 2일 RSI < 10 (볼린저 하단 + 단기 급락이 겹칠 때만)
⑤ 횡단면(BRAIN 형태): 10일 평균 신호까지, 앞/뒤 절반
"""
import numpy as np
import pandas as pd

import bb_lib as B


def rsi(cf, n=2):
    d = cf.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def gross_cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


BEST = {"KR": dict(k=2.5, regime=True), "US": dict(H=20)}
rows, trade_cmp, xs, rets = [], [], [], {}
for name in ["KR", "US"]:
    mk = B.market(name)
    z, up = pd.read_pickle(B.WORK / f"feat_{name}.pkl")
    best = BEST[name]
    lab = ", ".join(f"{a}={b}" for a, b in best.items())
    full = B.run(mk, z, up, **best)
    rets[f"{name} 최선 후보"] = full["ret"]
    rets[f"{name} 지수"] = mk["bench"].loc[full["ret"].index]
    pd.to_pickle(full, B.WORK / f"best_{name}.pkl")
    # ① 건당 수익 비교
    for seed in range(3):
        rr = B.run(mk, z, up, random_seed=seed, ignore_z=True, cost=0.0, **best)
        t = rr["trades"]
        trade_cmp.append({"시장": name, "구분": f"무작위 {seed}", "거래 수": len(t), "건당 평균": t["수익"].mean(),
                          "건당 중앙값": t["수익"].median(), "승률": (t["수익"] > 0).mean(), "평균 보유일": t["보유일"].mean()})
    t = full["trades"]
    trade_cmp.append({"시장": name, "구분": f"볼린저 {lab}", "거래 수": len(t), "건당 평균": t["수익"].mean(),
                      "건당 중앙값": t["수익"].median(), "승률": (t["수익"] > 0).mean(), "평균 보유일": t["보유일"].mean()})
    # ② 기간 나누기 ③ 비용 2배
    idx = full["ret"].index
    mid = idx[len(idx) // 2]
    tests = [("전체", {}), ("앞 절반", dict(end=mid)), ("뒤 절반", dict(start=mid)), ("2024년까지", dict(end="2024-12-31")),
             ("비용 2배", dict(cost=mk["cost"] * 2))]
    for tl, extra in tests:
        res = B.run(mk, z, up, **best, **extra)
        m = B.summarize(mk, res, f"{name} {lab} · {tl}")
        m["비용 전 연수익"] = gross_cagr(res["gross"])
        rows.append(m)
    # ④ 2일 RSI < 10
    R2 = rsi(mk["C"].ffill())
    for kk in [2.0, 1.5]:
        res = B.run(mk, z, up, rsi=R2, rsi_max=10, **{**best, "k": kk})
        m = B.summarize(mk, res, f"{name} {lab} + 2일 RSI<10, k={kk}")
        m["비용 전 연수익"] = gross_cagr(res["gross"])
        rows.append(m)
        if kk == 2.0:
            rets[f"{name} RSI 결합"] = res["ret"]
    # ⑤ 횡단면
    for w in [1, 5, 10]:
        zz = z if w == 1 else z.rolling(w, min_periods=max(2, w // 2)).mean()
        for per, st in [("전체", None), ("뒤 절반", mid)]:
            sp, ic, tv = B.xs_test(mk, zz, up, cond=True, start=st)
            s = B.xs_stats(sp, ic, cost_bps=25 if name == "KR" else 10, turn=tv)
            s["구분"] = f"{name} −z {w}일 평균 · {per}"
            xs.append(s)
    print(name, "끝", flush=True)

pd.DataFrame(rows).to_csv(B.OUT / "3_강건성.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(trade_cmp).to_csv(B.OUT / "3_건당비교.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(xs).set_index("구분").to_csv(B.OUT / "3_횡단면.csv", encoding="utf-8-sig")
B.E.yearly(rets).to_csv(B.OUT / "3_연도별.csv", encoding="utf-8-sig")
pd.to_pickle(rets, B.WORK / "rets3.pkl")
