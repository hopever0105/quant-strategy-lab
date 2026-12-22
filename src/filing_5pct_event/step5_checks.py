# -*- coding: utf-8 -*-
"""글렌 웰링 보고서용 추가 점검(B-18). 규칙은 그대로 두고 근거만 다시 확인한다. 실제 매매 없음. KRX 요청 없음.
실행: GW_FIX=1 python step5_checks.py   → results_fix/5_*.csv, 5_checks.txt
 1) 사건 겹침: 같은 날 같은 종목 보고를 1건으로 묶고, 진입 월별 평균의 t값(Newey-West)으로 다시 계산
 2) 상장 1년 안 종목을 유니버스에서 빼도 필터 효과가 남는가
 3) 비교 기준을 '빼지 않은 같은 묶음'(한 바구니 동일가중)으로 맞추고, 매달 교체 비용(편도 0.25%·0.50%)을 뺀 필터 효과
 4) 같은 규모 분위에서 같은 수를 무작위로 뺄 때(500번)
 5) 규모와 '최근 180일 안 가장 큰 60일 상승률'이 비슷하고 신규 5% 보고가 없는 종목을 대신 뺄 때(500번)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import gw_lib as G

assert G.FIX, "GW_FIX=1 로 실행"
out = G.Out()
mk = G.kr_market()
C, R = mk["C"], mk["R"]
idx = C.index
D10 = G.kr_deciles(mk)
dec = D10["dec"]
E = pd.read_csv(G.RES / "kr_events_bhar_rev1.csv", dtype={"code": str}, parse_dates=["date", "entry"])
E = E.sort_values(["date", "rcept_no"]).reset_index(drop=True)
E["multi"] = False
for c, g in E.groupby("code"):
    d = g["date"].values
    for k, t in zip(g.index, d):
        dd = (t - d).astype("timedelta64[D]").astype(int)
        E.at[k, "multi"] = ((dd >= 0) & (dd <= 30)).sum() >= 2
E["bad"] = E["multi"] | (E["pre"] >= 0.30)
# 확인: 보완 3 과 같은 건수
out(f"나쁜 사건 {int(E['bad'].sum())}건 / 전체 {len(E)}건")


def nwt(x, lag):
    x = pd.Series(x).dropna()
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return m.params[0], m.tvalues[0]


# ---------------------------------------------------------------- 1) 사건 겹침
act = E["ftype"] == "알려진행동주의"
base = (E["form"] == "일반") & E["ftype"].isin(["사모·벤처", "기타법인", "알려진행동주의"]) & ~E["self"] & ~E["ipo"].astype(bool) & (E["dec"] <= 5)
ipo = E["ipo"].astype(bool)
P1 = E["date"] < "2021-01-01"
rows = []
for nm, m in [("전체", E["bad"] | ~E["bad"]), ("약식", E["form"] == "약식"), ("일반", E["form"] == "일반"), ("처음 가설 대상", base), ("알려진 행동주의", act),
              ("나쁜 사건", E["bad"]), ("그 밖", ~E["bad"]), ("여러 보고", E["multi"]), ("공시 전 +30%", E["pre"] >= 0.30),
              ("나쁜 사건·상장 1년 지남", E["bad"] & ~ipo), ("그 밖·상장 1년 지남", ~E["bad"] & ~ipo), ("상장 1년 안", ipo),
              ("나쁜 사건 2015~2020", E["bad"] & P1), ("나쁜 사건 2021~2026", E["bad"] & ~P1)]:
    x = E[m].dropna(subset=["ab120"]).copy()
    x["v"] = x["ab120"].clip(-1, 5)
    u = x.groupby(["code", "date"])["v"].mean().reset_index()
    mon = u.groupby(u["date"].dt.to_period("M"))["v"].mean()
    mu, t = nwt(mon, 6)
    rows.append({"묶음": nm, "보고 건수": len(x), "보고 평균": x["v"].mean(), "보고 t": x["v"].mean() / x["v"].std() * np.sqrt(len(x)),
                 "종목·날짜 수": len(u), "종목·날짜 평균": u["v"].mean(), "월 수": len(mon), "월평균": mu, "월평균 t": t, "중앙값": u["v"].median(), "플러스": (u["v"] > 0).mean()})
T1 = pd.DataFrame(rows)
T1.to_csv(G.RES / "5_event_month_t.csv", index=False, encoding="utf-8-sig")
out(T1.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# ---------------------------------------------------------------- 필터 준비
me = [a for a in dec.index if a >= pd.Timestamp("2015-01-30")]
Cf = C.ffill()
run60 = Cf / Cf.shift(60) - 1
first = pd.to_datetime(mk["first"])
M = []
for a, b in zip(me, me[1:] + [idx[-1] + pd.Timedelta(days=1)]):
    q = dec.loc[a].dropna()
    codes = q.index[q <= 5]
    ia = idx.get_loc(a)
    days = R.index[(R.index > a) & (R.index <= b)]
    if len(days) == 0:
        continue
    g = (1 + R.loc[days, codes].clip(-0.95, 3.0).fillna(0.0)).cumprod().values
    rec = E[(E["i"] <= ia) & (E["date"] > a - pd.Timedelta(days=180))]
    bad = np.isin(codes, rec.loc[rec["bad"], "code"].unique())
    anyf = np.isin(codes, rec["code"].unique())
    young = ((a - first.reindex(codes)).dt.days < 365).values
    lo = idx.searchsorted(a - pd.Timedelta(days=180))
    mx = run60.iloc[lo:ia + 1][codes].max().fillna(0).values
    M.append(dict(a=a, days=days, codes=np.array(codes), g=g, bad=bad, anyf=anyf, young=young, mx=mx, dec=q[codes].astype(int).values))
out(f"월 {len(M)}개, 소형 평균 {np.mean([len(m['codes']) for m in M]):.0f}종목, 나쁜 사건 평균 {np.mean([m['bad'].sum() for m in M]):.0f}종목, 상장 1년 안 {np.mean([m['young'].mean() for m in M]):.1%}, 나쁜 사건 중 상장 1년 안 {np.mean([m['young'][m['bad']].mean() for m in M if m['bad'].any()]):.1%}")
ALL = pd.DatetimeIndex(np.concatenate([m["days"].values for m in M]))


def series(sel, cost=0.0):
    """sel(m) → 보유할 종목 True/False. 월초 동일 금액, 월중 그대로. cost = 편도 비용(전달 말 흘러간 비중 → 새 동일가중 차이 전부에)"""
    r, prev, tos = [], {}, []
    for m in M:
        k = sel(m)
        gg = m["g"][:, k]
        v = gg.mean(axis=1)
        rr = v / np.concatenate([[1.0], v[:-1]]) - 1
        cd = m["codes"][k]
        w = 1.0 / len(cd)
        cur = dict.fromkeys(cd, w)
        to = sum(abs(cur.get(c, 0) - prev.get(c, 0)) for c in set(cur) | set(prev))
        tos.append(to)
        rr[0] = (1 + rr[0]) * (1 - cost * to) - 1
        r.append(rr)
        end = gg[-1] / gg[-1].sum()
        prev = dict(zip(cd, end))
    return pd.Series(np.concatenate(r), index=ALL), np.mean(tos[1:]) * 12


def eff(k, b, nm):
    sp = k - b
    ms = (1 + k).groupby(k.index.to_period("M")).prod() - (1 + b).groupby(b.index.to_period("M")).prod()
    yr = (1 + k).groupby(k.index.year).prod() - (1 + b).groupby(b.index.year).prod()
    mu, t = nwt(ms, 6)
    mk_, mb = G.metrics(k, mk["rf"]), G.metrics(b, mk["rf"])
    return {"비교": nm, "기준 CAGR": mb["CAGR"], "빼기 CAGR": mk_["CAGR"], "차이": mk_["CAGR"] - mb["CAGR"], "일간 t": sp.mean() / sp.std() * np.sqrt(len(sp)),
            "월간 효과(연)": mu * 12, "월간 t": t, "이긴 해": f"{int((yr > 0).sum())}/{len(yr)}", "기준 MDD": mb["MDD"], "빼기 MDD": mk_["MDD"], "기준 샤프": mb["샤프"], "빼기 샤프": mk_["샤프"]}


allm = lambda m: np.ones(len(m["codes"]), bool)  # noqa: E731
old = lambda m: ~m["young"]  # noqa: E731
rows = []
for cost in (0.0, 0.0025, 0.005):
    b, tb = series(allm, cost)
    k, tk = series(lambda m: ~m["bad"], cost)
    r = eff(k, b, f"소형 전체, 편도 비용 {cost:.2%}")
    r.update({"기준 회전율": tb, "빼기 회전율": tk})
    rows.append(r)
    if cost == 0.0:
        base0, keep0 = b, k
    if cost == 0.0025:
        base1, keep1 = b, k
b, tb = series(old)
k, tk = series(lambda m: ~m["young"] & ~m["bad"])
r = eff(k, b, "상장 1년 지난 소형만, 비용 전")
r.update({"기준 회전율": tb, "빼기 회전율": tk})
rows.append(r)
keepO = k
b, tb = series(old, 0.0025)
k, tk = series(lambda m: ~m["young"] & ~m["bad"], 0.0025)
r = eff(k, b, "상장 1년 지난 소형만, 편도 0.25%")
r.update({"기준 회전율": tb, "빼기 회전율": tk})
rows.append(r)
k, tk = series(old)
r = eff(k, base0, "상장 1년 안 종목만 빼기, 비용 전")
r.update({"빼기 회전율": tk})
rows.append(r)
k, tk = series(lambda m: ~m["anyf"], 0.0025)
r = eff(k, base1, "신규 5% 보고 전부 빼기, 편도 0.25%")
r.update({"빼기 회전율": tk})
rows.append(r)
for nm, lo_, hi_ in [("2015~2020", "2015-01-01", "2020-12-31"), ("2021~2026", "2021-01-01", "2026-12-31")]:
    rows.append(eff(keep1[lo_:hi_], base1[lo_:hi_], f"소형 전체, 편도 0.25%, {nm}"))
T2 = pd.DataFrame(rows)
T2.to_csv(G.RES / "5_filter_common.csv", index=False, encoding="utf-8-sig")
out(T2.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
YR = pd.DataFrame({"소형 동일가중": base1, "빼기": keep1})
YR = (1 + YR).groupby(YR.index.year).prod() - 1
YR["효과"] = YR["빼기"] - YR["소형 동일가중"]
YR["코스피"] = (1 + mk["bench"].reindex(ALL)).groupby(ALL.year).prod() - 1
YR.to_csv(G.RES / "5_yearly_net.csv", encoding="utf-8-sig")
out(YR.to_string(float_format=lambda v: f"{v:+.3f}"))
pd.DataFrame({"소형": base1, "빼기": keep1, "소형 비용전": base0, "빼기 비용전": keep0}).to_csv(G.RES / "5_daily.csv", encoding="utf-8-sig")
kk = mk["bench"].reindex(ALL)
out("코스피: " + G.fmt(G.metrics(kk, mk["rf"])))

# ---------------------------------------------------------------- 4)·5) 무작위로 빼기
rng = np.random.default_rng(20261222)
N = 500


def draw(pool_fn, need_fn, key_fn, drop_young=False):
    """달마다 key 가 같은 칸에서 need 수만큼 pool 에서 무작위로 뽑아 뺀다. 반환: 월수익 차이(뺀 것 − 기준)의 N×월 배열"""
    res = np.zeros((N, len(M)))
    short = 0
    tot = 0
    for j, m in enumerate(M):
        use = ~m["young"] if drop_young else np.ones(len(m["codes"]), bool)
        fin = m["g"][-1]
        n = use.sum()
        S0 = fin[use].sum()
        need, pool, key = need_fn(m) & use, pool_fn(m) & use, key_fn(m)
        s = np.zeros(N)
        cnt = 0
        for kv in np.unique(key[need]):
            p = np.where(pool & (key == kv))[0]
            c = int((need & (key == kv)).sum())
            tot += c
            if len(p) < c:
                short += c - len(p)
                c = len(p)
            if c == 0:
                continue
            o = np.argsort(rng.random((N, len(p))), axis=1)[:, :c]
            s += fin[p][o].sum(axis=1)
            cnt += c
        res[:, j] = (S0 - s) / (n - cnt) - S0 / n
    return res, short / max(tot, 1)


def real(drop_young=False):
    x = []
    for m in M:
        use = ~m["young"] if drop_young else np.ones(len(m["codes"]), bool)
        f = m["g"][-1]
        x.append(f[use & ~m["bad"]].mean() - f[use].mean())
    return np.array(x)


def bkt(m):
    """규모 분위 × 최근 180일 최대 60일 상승률 5칸(고정 경계 10·30·60·100%)"""
    return m["dec"] * 10 + np.digitize(m["mx"], [0.10, 0.30, 0.60, 1.00])


rows, dist = [], {}
for nm, pool, key, dy in [("같은 규모에서 무작위", allm, lambda m: m["dec"], False),
                          ("규모·과거 급등 정도가 비슷하고 신규 보고 없는 종목", lambda m: ~m["anyf"], bkt, False),
                          ("위와 같음, 상장 1년 지난 종목만", lambda m: ~m["anyf"], bkt, True)]:
    res, sh = draw(pool, lambda m: m["bad"], key, dy)
    e = res.mean(axis=1) * 12
    x = real(dy)
    re = x.mean() * 12
    d = x - res.mean(axis=0)
    mu, t = nwt(d, 6)
    rows.append({"대신 뺀 것": nm, "실제 효과(연)": re, "무작위 중앙": np.median(e), "무작위 95%": np.quantile(e, 0.95), "무작위 최대": e.max(), "백분위": (e < re).mean(),
                 "실제 − 무작위 평균(연)": mu * 12, "차이 t": t, "모자란 비율": sh})
    dist[nm] = e
T3 = pd.DataFrame(rows)
T3.to_csv(G.RES / "5_random_exclude.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(dist).to_csv(G.RES / "5_random_dist.csv", index=False, encoding="utf-8-sig")
out(T3.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
out.save("5_checks.txt")
