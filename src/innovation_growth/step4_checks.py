# -*- coding: utf-8 -*-
"""캐시 우드 보고서용 추가 점검(B-19). 규칙은 그대로, 시가총액을 고친 패널(work/v2_mcapfix) 사용. 실제 매매 없음. KRX 요청 없음.
실행: python step4_checks.py → results/v2_mcapfix/4_*.csv, 4_checks.txt
 1) 비교 지수의 첫 거래일(2011-10-04) 수익률이 0으로 들어가 있던 것을 고쳐 핵심 표 다시
 2) 실제 ARKK 펀드(야후 수정종가)와 같은 기간 비교
 3) 같은 업종 풀 무작위 500번 — 기여 상위 5% 종목을 양쪽 모두에서 뺐을 때
 4) 매수 시점을 1·2개월 늦췄을 때
 5) 금리 국면 효과를 SPY·QQQ·혁신 업종 전체 대비로, 국면 차이의 t값까지
 6) 업종 표시가 현재 분류인지, 업종 비중·최근 종목
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import cw_lib as W

A = W.A
W.RES = W.HERE / "results" / "v2_mcapfix"
W.WORK = W.HERE / "work" / "v2_mcapfix"
out = W.Out()
S = W.us_panel()
ff = A.ff6()
START = pd.Timestamp("2011-10-01")
SPEC = {"기본": {}, "업종 + R&D": dict(rev=None), "업종 + 성장": dict(rnd=None), "혁신 업종 전체": dict(rev=None, rnd=None)}
R, BK = {}, {}
for n, P in SPEC.items():
    BK[n] = W.us_books(S, {**P, "name": n})
    r, _ = A.follow(BK[n], n)
    R[n] = r[r.index > START]
idx = R["기본"].index
for t in ("SPY", "QQQ", "RSP"):
    R[t] = A.adj(t).pct_change().reindex(idx).fillna(0.0)
rf = A.rf_daily(idx)
out("첫날", idx[0].date(), {k: round(float(v.iloc[0]), 4) for k, v in R.items()})


def reg(y, x):
    d = pd.concat([y - rf, x - rf], axis=1).dropna()
    m = sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1].rename("x"))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return m.params["const"] * 252, m.tvalues["const"], m.params["x"]


rows = []
for n, r in R.items():
    for seg, a, b in [("전체", "2011", "2026"), ("앞 2011-10~2018", "2011", "2018"), ("뒤 2019~", "2019", "2026")]:
        x = r[a:b]
        m = A.metrics(x, rf, R["SPY"])
        m.update(A.ff_alpha(x, ff))
        if n not in ("SPY",):
            m["QQQ알파"], m["QQQt"], m["QQQβ"] = reg(x, R["QQQ"][a:b]) if n != "QQQ" else (np.nan,) * 3
            m["업종알파"], m["업종t"], m["업종β"] = reg(x, R["혁신 업종 전체"][a:b]) if n != "혁신 업종 전체" else (np.nan,) * 3
        q = R["QQQ"][a:b]
        yq = (1 + x).groupby(x.index.year).prod() - (1 + q).groupby(q.index.year).prod()
        m["QQQ 이긴 해"] = f"{int((yq > 1e-9).sum())}/{len(yq)}"
        rows.append({"전략": n, "구간": seg, **m})
T1 = pd.DataFrame(rows)
T1.to_csv(W.RES / "4_core.csv", index=False, encoding="utf-8-sig")
out(T1[["전략", "구간", "CAGR", "MDD", "샤프", "변동성", "이긴 해", "QQQ 이긴 해", "FF6알파", "FF6t", "QQQ알파", "QQQt", "업종알파", "업종t"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
pd.DataFrame(R).to_csv(W.RES / "4_daily.csv", encoding="utf-8-sig")
A.yearly(R).to_csv(W.RES / "4_yearly.csv", encoding="utf-8-sig")

# ------------------------------------------------------------ 2) ARKK
fn = W.WORK / "arkk.pkl"
if not fn.exists():
    import yfinance as yf
    x = yf.download("ARKK", start="2014-10-01", auto_adjust=True, progress=False)["Close"]
    x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
    x.index = pd.to_datetime(x.index).tz_localize(None)
    x.to_pickle(fn)
ark = pd.read_pickle(fn).pct_change().dropna()
j = ark.index.intersection(idx)
out(f"ARKK {j[0].date()}~{j[-1].date()} {len(j)}일")
rows = []
Z = {"ARKK": ark.reindex(j), **{k: R[k].reindex(j) for k in ("기본", "업종 + R&D", "QQQ", "SPY")}}
for seg, a, b in [("전체", "2014", "2026"), ("2014-11~2020", "2014", "2020"), ("2021~2026", "2021", "2026")]:
    for n, r in Z.items():
        m = A.metrics(r[a:b], rf, R["SPY"])
        m.update(A.ff_alpha(r[a:b], ff))
        rows.append({"구간": seg, "이름": n, "기본과 상관": r[a:b].corr(Z["기본"][a:b]), "QQQ와 상관": r[a:b].corr(Z["QQQ"][a:b]), **m})
T2 = pd.DataFrame(rows)
T2.to_csv(W.RES / "4_arkk.csv", index=False, encoding="utf-8-sig")
A.yearly(Z).to_csv(W.RES / "4_arkk_yearly.csv", encoding="utf-8-sig")
Z["ARKK"].to_csv(W.RES / "4_arkk_daily.csv", encoding="utf-8-sig")
out(T2[["구간", "이름", "CAGR", "MDD", "샤프", "변동성", "FF6알파", "FF6t", "βSMB", "βHML", "βRMW", "기본과 상관"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
out(A.yearly(Z).to_string(float_format=lambda v: f"{v:+.3f}"))

# ------------------------------------------------------------ 3) 무작위(분기 보유 수익 행렬, 비용 전)
keys = sorted(BK["기본"])
spy = A.adj("SPY")
names = sorted(S.loc[S["innov"], "yf"].unique())
PX = pd.DataFrame({t: A.adj(t).reindex(spy.index).ffill(limit=5) for t in names if A.adj(t) is not None})
LAST = {t: A.adj(t).dropna().iloc[-1] for t in PX.columns}


def qmat(lag):
    """분기별 (매수일→다음 분기 매수일) 보유 수익. lag = 매수일을 늦추는 거래일 수"""
    e = [spy.index[min(spy.index.get_loc(BK["기본"][k][0]) + lag, len(spy.index) - 1)] for k in keys] + [spy.index[-1]]
    a = PX.loc[e[:-1]].values
    b = PX.ffill().loc[e[1:]].values
    q = b / a - 1
    s = spy.loc[e].values
    qq = A.adj("QQQ").reindex(spy.index).ffill().loc[e].values
    return q, s[1:] / s[:-1] - 1, qq[1:] / qq[:-1] - 1, (e[-1] - e[0]).days / 365.25


ci = {t: i for i, t in enumerate(PX.columns)}
Q0, qs, qq, yrs = qmat(0)
pool = [np.array([ci[t] for t in S[(S["t0"] == k) & S["innov"]]["yf"] if t in ci and np.isfinite(Q0[i, ci[t]])]) for i, k in enumerate(keys)]
pick = {n: [np.array([ci[t] for t in BK[n][k][1][n].index if t in ci and np.isfinite(Q0[i, ci[t]])]) for i, k in enumerate(keys)] for n in SPEC}


def cg(pk, Q, y, ex=None):
    v = 1.0
    for i, p in enumerate(pk):
        p = p if ex is None else p[~np.isin(p, ex)]
        v *= 1 + (np.nanmean(Q[i, p]) if len(p) else 0.0)
    return v ** (1 / y) - 1


def top5(pk, Q):
    c = np.zeros(Q.shape[1])
    seen = np.zeros(Q.shape[1], bool)
    for i, p in enumerate(pk):
        if len(p):
            c[p] += np.nan_to_num(Q[i, p]) / len(p)
            seen[p] = True
    k = max(1, int(round(seen.sum() * 0.05)))
    return np.argsort(-c)[:k]


rng = np.random.default_rng(20261222)
rows, dist = [], {}
for n in ("기본", "업종 + R&D"):
    a0, tp = cg(pick[n], Q0, yrs), top5(pick[n], Q0)
    a1 = cg(pick[n], Q0, yrs, tp)
    z = []
    for _ in range(500):
        rp = [rng.choice(pool[i], size=min(len(p), len(pool[i])), replace=False) for i, p in enumerate(pick[n])]
        z.append((cg(rp, Q0, yrs), cg(rp, Q0, yrs, top5(rp, Q0))))
    # 뽑힌 종목 수가 더 많은 무작위와 비교가 다르므로 '항상 같은 종목을 이어 갖는' 정도(교체율)도 맞춘 대조: 종목 번호를 분기 안에서 섞지 않고 종목별 고정 난수로 뽑기
    z2 = []
    for _ in range(500):
        u = rng.random(Q0.shape[1])
        rp = [pool[i][np.argsort(u[pool[i]])[:len(p)]] for i, p in enumerate(pick[n])]
        z2.append((cg(rp, Q0, yrs), cg(rp, Q0, yrs, top5(rp, Q0))))
    for lab, zz in (("분기마다 새로 뽑기", np.array(z)), ("한번 뽑으면 이어 갖기", np.array(z2))):
        rows.append({"전략": n, "무작위": lab, "실제": a0, "무작위 중앙": np.median(zz[:, 0]), "5%": np.quantile(zz[:, 0], .05), "95%": np.quantile(zz[:, 0], .95), "백분위": (zz[:, 0] < a0).mean(),
                     "실제 제거 뒤": a1, "무작위 제거 뒤": np.median(zz[:, 1]), "제거 뒤 백분위": (zz[:, 1] < a1).mean(), "뺀 종목": ",".join(PX.columns[tp])})
        dist[f"{n}|{lab}"] = zz[:, 0]
        dist[f"{n}|{lab}|제거"] = zz[:, 1]
T3 = pd.DataFrame(rows)
T3.to_csv(W.RES / "4_random.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(dist).to_csv(W.RES / "4_random_dist.csv", index=False, encoding="utf-8-sig")
out(T3.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# ------------------------------------------------------------ 4) 늦게 사기
rows = []
for lag in (0, 5, 21, 42):
    Q, s, q, y = qmat(lag)
    rows.append({"늦춘 거래일": lag, **{n: cg(pick[n], Q, y) for n in SPEC}, "SPY": np.prod(1 + s) ** (1 / y) - 1, "QQQ": np.prod(1 + q) ** (1 / y) - 1})
T4 = pd.DataFrame(rows)
T4.to_csv(W.RES / "4_entry_lag.csv", index=False, encoding="utf-8-sig")
out(T4.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# ------------------------------------------------------------ 5) 금리 국면
regm, lvl, _ = W.rate_regime_us(idx)
rows = []
for n in ("기본", "업종 + R&D"):
    for bn in ("SPY", "QQQ", "혁신 업종 전체"):
        ex = R[n] - R[bn]
        X = pd.DataFrame({"const": 1.0, "하락": (regm == 0).astype(float)})
        m = sm.OLS(ex, X).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
        rows.append({"전략": n, "비교": bn, "하락기": ex[regm == 0].mean() * 252, "상승기": ex[regm == 1].mean() * 252, "차이": m.params["하락"] * 252, "차이 t": m.tvalues["하락"]})
ex = R["QQQ"] - R["SPY"]
m = sm.OLS(ex, X).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
rows.append({"전략": "QQQ", "비교": "SPY", "하락기": ex[regm == 0].mean() * 252, "상승기": ex[regm == 1].mean() * 252, "차이": m.params["하락"] * 252, "차이 t": m.tvalues["하락"]})
T5 = pd.DataFrame(rows)
T5.to_csv(W.RES / "4_regime.csv", index=False, encoding="utf-8-sig")
out(T5.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# ------------------------------------------------------------ 6) 업종 표시
for t in ("NFLX", "GOOGL", "META", "AMZN", "TSLA"):
    x = S[S["yf"] == t].sort_values("t0")
    if len(x):
        out(f"{t}: {x['t0'].iloc[0].date()} {x['sector'].iloc[0]} → {x['t0'].iloc[-1].date()} {x['sector'].iloc[-1]}")
G = pd.concat([v[2] for v in BK["기본"].values()])
out("업종 비중(종목·분기):", G["sector"].value_counts(normalize=True).round(3).to_dict())
out("최근 선택:", keys[-1].date(), ",".join(BK["기본"][keys[-1]][1]["기본"].index))
out("영업이익 적자 비율", round(float((G["op_margin"] <= 0).mean()), 3), "| 시총 백분위 중앙", round(float(G["p_mcap"].median()), 1), "| 주가/매출 백분위 중앙", round(float(G["p_ps"].median()), 1))
out.save("4_checks.txt")
