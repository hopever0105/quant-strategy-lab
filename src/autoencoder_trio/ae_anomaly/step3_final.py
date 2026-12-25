# -*- coding: utf-8 -*-
"""보완 3(최종): 한국 '오차 변화 높음 → 줄이기'가 진짜인지
① 무작위 대조 20개(같은 비율로 무작위 주에 50% 줄이기) → 샤프 분포와 오차 변화 규칙의 순위
② 주간 예측 회귀(HAC 4주): 다음 5일 지수 수익 ~ 오차 변화 104주 백분위 + 지난 5일 지수 수익 + 지수 변동성 104주 백분위
   (오차 변화가 단순한 지수 단기 반전·변동성의 다른 이름인지), 앞(2005~2015)/뒤(2016~)
③ 오차 변화와 지난 5일 지수 수익·유니버스 평균 오차 수준의 상관
④ 구간·2026 제외·연도별은 step2_rounds.py 3 으로(results/r3_*)
출력: results/f_무작위.csv, f_회귀.csv
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "deep_learning_five/lstm_regime"))
import rg_lib as G  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT, WORK = HERE / "results", HERE / "work"
START = pd.Timestamp("2005-01-01")
RAND, REG = [], []


def roll_pct(s, n=104, minp=52):
    return s.rolling(n, min_periods=minp).apply(lambda v: (v <= v[-1]).mean(), raw=True)


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    idx = pd.read_pickle(WORK / f"idx_{name}.pkl")
    idx["err_chg"] = roll_pct(idx["err_mean"] - idx["err_mean"].shift(1).rolling(13).mean())
    idx["ivol_rp"] = roll_pct(idx["ivol"])
    P = (1 + r).cumprod()
    idx["past5"] = (P / P.shift(5) - 1).reindex(idx.index)
    idx["fwd5"] = (P.shift(-6) / P.shift(-1) - 1).reindex(idx.index)     # d+1 종가 → d+6 종가
    day = r.index[r.index >= START]

    def wk(flag):
        s = pd.Series(np.where(flag, 0.5, 1.0), index=idx.index)
        return s.reindex(day.union(s.index)).ffill().reindex(day).fillna(1.0)
    flag = (idx["err_chg"] > 0.8).values
    met, _, _ = G.run(mk, r, rf, wk(flag), "오차 변화", START)
    sh = []
    rate = float(flag.mean())
    for s in range(20):
        f2 = np.random.default_rng(100 + s).random(len(idx)) > 1 - rate
        m2, _, _ = G.run(mk, r, rf, wk(f2), f"무작위 {s}", START)
        sh.append(m2["샤프"])
    sh = np.array(sh)
    RAND.append({"시장": name, "오차 변화 > 0.8 → 50% 샤프": met["샤프"], "무작위 20개 샤프 평균": sh.mean(), "무작위 최소": sh.min(), "무작위 최대": sh.max(),
                 "무작위 중 이보다 높은 수": int((sh >= met["샤프"]).sum()), "줄인 주 비율": rate})
    print(f"  [무작위] {name}: 오차 변화 규칙 샤프 {met['샤프']:.3f} vs 무작위 20개 평균 {sh.mean():.3f} (범위 {sh.min():.3f}~{sh.max():.3f}), 더 높은 무작위 {int((sh >= met['샤프']).sum())}개, 줄인 주 비율 {rate:.2f}")
    x = idx.dropna(subset=["err_chg", "ivol_rp", "past5", "fwd5"])
    x = x[x.index >= START]
    c1 = x["err_chg"].corr(x["past5"], method="spearman")
    c2 = x["err_chg"].corr(x["ivol_rp"], method="spearman")
    print(f"  [상관] {name}: 오차 변화 − 지난 5일 지수 수익 {c1:+.2f}, 오차 변화 − 지수 변동성 백분위 {c2:+.2f}")
    for seg, a, b in [("전체", "2005-01-01", "2026-12-31"), ("앞 2005~2015", "2005-01-01", "2015-12-31"), ("뒤 2016~", "2016-01-01", "2026-12-31"),
                      ("2026 제외", "2005-01-01", "2025-12-31")]:
        y = x[(x.index >= a) & (x.index <= b)]
        for spec, cols in [("오차 변화만", ["err_chg"]), ("+ 지난 5일·변동성", ["err_chg", "past5", "ivol_rp"])]:
            o = sm.OLS(y["fwd5"], sm.add_constant(y[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            REG.append({"시장": name, "구간": seg, "식": spec, "오차 변화 계수(주 수익, 백분위 0→1)": o.params["err_chg"], "t": o.tvalues["err_chg"],
                        "지난 5일 계수": o.params.get("past5", np.nan), "지난 5일 t": o.tvalues.get("past5", np.nan), "주 수": len(y),
                        "오차 변화 높음(>0.8) 주 다음 5일 평균": y.loc[y["err_chg"] > 0.8, "fwd5"].mean(), "나머지 주 평균": y.loc[y["err_chg"] <= 0.8, "fwd5"].mean()})
            rr = REG[-1]
            print(f"  [회귀] {name} {seg} {spec}: 계수 {rr['오차 변화 계수(주 수익, 백분위 0→1)']:+.4f} (t {rr['t']:.2f}) | 높음 주 다음 5일 {rr['오차 변화 높음(>0.8) 주 다음 5일 평균']:+.2%} vs 나머지 {rr['나머지 주 평균']:+.2%} | 주 {len(y)}")
pd.DataFrame(RAND).to_csv(OUT / "f_무작위.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(REG).to_csv(OUT / "f_회귀.csv", index=False, encoding="utf-8-sig")
