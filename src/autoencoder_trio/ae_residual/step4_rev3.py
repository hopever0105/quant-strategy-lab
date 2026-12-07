# -*- coding: utf-8 -*-
"""보완 3(최종): 오차 빼기 반전(rev5_lowerr)이 진짜인지 마지막 점검
① 무작위 3분의 1 중립 위약(시드 0·1·2) — '3분의 1을 빼는 것' 자체의 효과
② 주간 롱숏(상위 10% − 하위 10%, 비용 전) 일간 수익: 연도별, 앞(2005~2015)/뒤(2016~) t, 2026 제외
③ 요인 회귀(한국: 시장·규모·모멘텀·1개월 반전·저변동, 미국: FF6 + 1개월 반전 + 저변동 — CB.factors) 롱숏 비용 전
④ 쏠림: 주간 표본 상위 10% − 유니버스 다음 5일 초과, 다음 5일 수익 상위 5% 표본을 양쪽에서 뺀 뒤
출력: results/4_전략.csv(위약 포함 평가), 4_롱숏.csv, 4_연도별_롱숏.csv, 4_요인.csv, 4_쏠림.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["KR", "US"]
C, EC, CB = A.C, A.EC, A.CB
p = A.p
t0 = time.time()
LS, YR, FAC, CUT = [], {}, [], []
TAGS = ["rev5", "rev5z", "rev21", "rev5_lowerr", "rev5_lowvol", "ae_res5", "ae_mask"]


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s))


items = []
for name in names:
    mk = EC.mk_of(name)
    nd = C.next_day_map(mk)
    Rr = mk["R"].astype("float64").fillna(0.0)
    f, fcols = CB.factors(mk)
    preds = {t: pd.read_pickle(A.WORK / f"pred_{t}_{name}.pkl") for t in TAGS}
    base = preds["rev5"].copy()
    base["rk"] = base.groupby("d")["p"].rank(pct=True)
    for s in (0, 1, 2):
        rng = np.random.default_rng(s)
        u = rng.random(len(base))
        hi = base.assign(u=u).groupby("d")["u"].transform(lambda v: v.rank(pct=True) > 2 / 3)
        pr = base[["d", "code", "ret", "ret21", "y", "y21"]].copy()
        pr["rk"] = base["rk"].values
        pr["p"] = np.where(hi.values, 0.5, base["rk"].values)
        preds[f"rev5_rand{s}"] = pr
        items.append((f"rev5_rand{s} 주간 상위10", name, pr, {"q": 0.1, "freq": "W", "target": "ret"}))
    for t, pr in preds.items():
        W, WS = C.weights(pr, q=0.1, freq="W", nd=nd)
        rl = C.E.backtest(Rr, mk["rf"], W, cost=0.0, end=mk["U"].index[-1])["ret"]
        rs = C.E.backtest(Rr, mk["rf"], WS, cost=0.0, end=mk["U"].index[-1])["ret"]
        ls = (rl - rs.reindex(rl.index).fillna(0))
        ls = ls[ls.index >= pr["d"].min()]
        mo = (1 + ls).groupby(ls.index.to_period("M")).prod() - 1
        a_ = mo[mo.index.year <= 2015]
        b_ = mo[mo.index.year >= 2016]
        c_ = mo[mo.index.year <= 2025]
        LS.append({"시장": name, "점수": t, "롱숏 월 평균": mo.mean(), "t": tstat(mo), "앞 2005~2015 월": a_.mean(), "앞 t": tstat(a_),
                   "뒤 2016~ 월": b_.mean(), "뒤 t": tstat(b_), "2026 제외 월": c_.mean(), "2026 제외 t": tstat(c_),
                   "이긴 해": int(((1 + ls).groupby(ls.index.year).prod() - 1 > 0).sum()), "해 수": int(ls.index.year.nunique())})
        YR[f"{name} {t}"] = (1 + ls).groupby(ls.index.year).prod() - 1
        if t in ("rev5", "rev5_lowerr", "rev5_lowvol", "ae_res5"):
            row = CB.freg(ls, f, fcols, excess=False)
            FAC.append({"시장": name, "점수": t, **row})
            p(f"  [요인] {name} {t} 롱숏: 알파 {row['알파(연)']:+.1%} (t {row['알파t']:.2f}) " + " ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in fcols))
            x = pr.dropna(subset=["ret"]).copy()
            x["top"] = x.groupby("d")["p"].rank(pct=True) > 0.9
            x["big"] = x.groupby("d")["ret"].rank(pct=True) > 0.95
            a = x.groupby("d").apply(lambda g: g.loc[g["top"], "ret"].mean() - g["ret"].mean())
            b2 = x.groupby("d").apply(lambda g: g.loc[g["top"] & ~g["big"], "ret"].mean() - g.loc[~g["big"], "ret"].mean())
            CUT.append({"시장": name, "점수": t, "상위 10% 초과 주 평균": a.mean(), "t": tstat(a), "상위 5% 표본 뺀 뒤": b2.mean(), "뺀 뒤 t": tstat(b2)})
            p(f"  [쏠림] {name} {t}: 상위 10% 초과 주 {a.mean():+.3%} (t {tstat(a):.2f}) → 상위 5% 뺀 뒤 {b2.mean():+.3%} (t {tstat(b2):.2f})")
        r_ = LS[-1]
        p(f"  [롱숏] {name} {t}: 월 {r_['롱숏 월 평균']:+.2%} (t {r_['t']:.2f}) | 앞 {r_['앞 2005~2015 월']:+.2%} (t {r_['앞 t']:.2f}) 뒤 {r_['뒤 2016~ 월']:+.2%} (t {r_['뒤 t']:.2f}) | 2026 제외 t {r_['2026 제외 t']:.2f} | 이긴 해 {r_['이긴 해']}/{r_['해 수']}")
    p(f"  {name} {time.time() - t0:.0f}초")
pd.DataFrame(LS).to_csv(A.OUT / "4_롱숏.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(YR).to_csv(A.OUT / "4_연도별_롱숏.csv", encoding="utf-8-sig")
pd.DataFrame(FAC).to_csv(A.OUT / "4_요인.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CUT).to_csv(A.OUT / "4_쏠림.csv", index=False, encoding="utf-8-sig")
EC.run("4", items, cost_mults=(1.0,), log=p)
p(f"끝 {time.time() - t0:.0f}초")
