# -*- coding: utf-8 -*-
"""2-19 캐시 우드 보완 1. 실제 매매 없음. KRX 요청 없음.
보완점(기본 결과를 보고):
 1) QQQ와 거의 같은 성과 → QQQ를 벤치로 한 알파(QQQ 회귀), 같은 업종 풀 무작위(같은 수) 대조 100번 + S&P 전체 무작위 100번.
 2) 조건 분해: 혁신 업종 전체 / 업종 + 매출 성장만 / 업종 + R&D만 / 업종 없이 성장 + R&D.
 3) 가설 2)·3): 비싼 종목(주가/매출 상위 20%) 빼기, 영업이익 흑자만.
 4) 가설 4): 기여 상위 5% 종목을 모든 분기에서 빼고 다시.
 5) 한국: 가격제한폭 초과 30건 원인, 흑자만·성장 기준 70/90, 업종판(생존편향 표시).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import cw_lib as W
A = W.A

out = W.Out()
W.touch_queue("2단계 보완1 실행 중")
ff = A.ff6()
S = W.us_panel()
START = pd.Timestamp("2011-10-01")


def run_us(books, name):
    r, rec = A.follow(books, name)
    return r[r.index > START], rec


base_b = W.us_books(S)
r0, rec0 = run_us(base_b, "캐시우드")
rf = A.rf_daily(r0.index)
B = W.bench_us(r0.index)


def qqq_alpha(r):
    d = pd.concat([r - rf, B["QQQ"] - rf], axis=1).dropna()
    d.columns = ["y", "q"]
    m = sm.OLS(d["y"], sm.add_constant(d["q"])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return m.params["const"] * 252, m.tvalues["const"], m.params["q"]


def line(nm, r, extra=""):
    m = A.metrics(r, rf, B["SPY"])
    m.update(A.ff_alpha(r, ff))
    qa, qt, qb = qqq_alpha(r)
    m.update({"QQQ알파": qa, "QQQt": qt, "QQQβ": qb})
    out(f"  {nm}: CAGR {m['CAGR']:+.1%} | SPY 대비 {m['초과CAGR']:+.1%} | MDD {m['MDD']:+.1%} | 샤프 {m['샤프']:.2f} | 변동성 {m['변동성']:.1%} | "
        f"6요인 {m['FF6알파']:+.1%}(t {m['FF6t']:+.2f}) | QQQ 대비 알파 {qa:+.1%}(t {qt:+.2f}, β {qb:.2f}) {extra}")
    return m


out("[1) 기본과 벤치]")
rows = {"기본": line("기본", r0)}
rows["QQQ"] = line("QQQ", B["QQQ"])

# 무작위
cnt = {k: len(v[1]["캐시우드"]) for k, v in base_b.items()}
cg0 = (1 + r0).prod() ** (252 / len(r0)) - 1
for pn, pool in [("혁신 업종 풀", lambda g: g["innov"]), ("S&P500 전체", None)]:
    res = []
    for sd in range(100):
        rb = W.us_random_books(S, cnt, seed=1000 + sd, pool=pool)
        rr, _ = run_us(rb, "무작위")
        res.append((1 + rr).prod() ** (252 / len(rr)) - 1)
    res = np.array(res)
    out(f"  무작위({pn}, 같은 분기·같은 수, 100번): CAGR 평균 {res.mean():+.1%}, 5~95% {np.percentile(res, 5):+.1%}~{np.percentile(res, 95):+.1%}, 기본 백분위 {(res < cg0).mean():.0%}")
    pd.Series(res).to_csv(W.RES / f"1_us_random_{'innov' if pool else 'all'}.csv", encoding="utf-8-sig")
    W.touch_queue(f"2단계 보완1 무작위 {pn} 끝")

out("[2) 조건 분해]")
for nm, P in [("혁신 업종 전체", dict(rev=None, rnd=None)), ("업종 + 매출 성장만", dict(rnd=None)), ("업종 + R&D만", dict(rev=None)),
              ("업종 없이 성장 + R&D", dict(innov=False)), ("성장 + R&D 상위 50%(완화)", dict(rev=50, rnd=50)), ("성장 + R&D 상위 15%(강화)", dict(rev=85, rnd=85))]:
    bk = W.us_books(S, {**P, "name": nm})
    r, rec = run_us(bk, nm)
    rows[nm] = line(nm, r, f"| 평균 {np.mean([len(v[1][nm]) for v in bk.values()]):.0f}종목")
out("[3) 가격·이익 조건]")
for nm, P in [("비싼 종목(주가/매출 상위 20%) 빼기", dict(ps_max=80)), ("비싼 종목만(주가/매출 상위 20%)", None), ("영업이익 흑자만", dict(prof=True)),
              ("적자만", None)]:
    if nm == "비싼 종목만(주가/매출 상위 20%)":
        bk = W.us_books(S, {"name": nm}, extra=lambda g: g["p_ps"] > 80)
    elif nm == "적자만":
        bk = W.us_books(S, {"name": nm}, extra=lambda g: g["op_margin"] <= 0)
    else:
        bk = W.us_books(S, {**P, "name": nm})
    r, rec = run_us(bk, nm)
    rows[nm] = line(nm, r, f"| 평균 {np.mean([len(v[1][nm]) for v in bk.values()]):.1f}종목, 빈 분기 {sum(len(v[1][nm]) == 0 for v in bk.values())}")
W.touch_queue("2단계 보완1 분해 끝")

# 4) 기여 상위 5% 종목 빼기
keys = sorted(base_b)
contrib = {}
for i, k in enumerate(keys):
    f, b, _ = base_b[k]
    t1 = base_b[keys[i + 1]][0] if i + 1 < len(keys) else A.adj("SPY").index[-1]
    w = b["캐시우드"]
    if len(w) == 0:
        continue
    for t in w.index:
        s = A.adj(t)
        if s is None:
            continue
        a, z = s[:f], s[:t1]
        if len(a) == 0 or len(z) == 0:
            continue
        contrib[t] = contrib.get(t, 0.0) + (z.iloc[-1] / a.iloc[-1] - 1) / len(w)
cs = pd.Series(contrib).sort_values(ascending=False)
ntop = max(1, int(round(len(cs) * 0.05)))
top = list(cs.index[:ntop])
out(f"[4) 기여 상위 5%] 뽑힌 적 있는 {len(cs)}종목 중 상위 {ntop}: " + ", ".join(f"{t}({v:+.2f})" for t, v in cs.head(ntop).items()))
cs.to_csv(W.RES / "1_us_contrib.csv", encoding="utf-8-sig")
bk = W.us_books(S, {"name": "상위5%제외"}, extra=lambda g: ~g.index.isin(top))
r, _ = run_us(bk, "상위5%제외")
rows["기여 상위 5% 종목 제외"] = line("기여 상위 5% 종목 제외", r)
pd.DataFrame(rows).T.to_csv(W.RES / "1_us_rows.csv", encoding="utf-8-sig")
W.log("2단계 보완1 미국 끝")
W.touch_queue("2단계 보완1 미국 끝, 한국 중")

# 5) 한국
L, c = W.kr_ctx()
fin = W.kr_growth(A.kr_fin())
Wt, recs = W.kr_weights(c, fin)
bt, mk = L.run(c, Wt, name="기본")
held = sorted(set().union(*[set(w.index) for w in Wt.values()]))
rr = c["r"][held].loc[bt["ret"].index[0]:]
lim = pd.DataFrame(np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)[:, None].repeat(rr.shape[1], 1), index=rr.index, columns=rr.columns)
bad = (rr.abs() > lim + 0.005).stack()
bad = bad[bad]
# 실제 보유 중이었는지
keys_k = sorted(Wt)
held_days = []
for (d, code) in bad.index:
    kk = [k for k in keys_k if k < d]
    held_days.append(bool(kk) and code in Wt[kk[-1]].index)
out(f"[5) 한국 가격제한폭 초과] {len(bad)}건, 그중 실제 보유 중 {sum(held_days)}건")
for (d, code), h in list(zip(bad.index, held_days))[:30]:
    out(f"  {d.date()} {code} {rr.at[d, code]:+.1%} 보유중={h} 이름={c.get('names', pd.Series(dtype=str)).get(code, '') if isinstance(c.get('names'), pd.Series) else ''}")
sec = W.kr_sector()
krow = {}
for nm, P, secx in [("기본(성장 80·20종목)", {}, None), ("성장 70·30종목", dict(sg=70, n=30), None), ("성장 90·20종목", dict(sg=90), None),
                    ("흑자만", dict(prof=True), None), ("업종판(지금 업종표, 생존편향)", dict(innov=True), sec)]:
    Wx, rx = W.kr_weights(c, fin, P, sector=secx)
    b, m = L.run(c, Wx, name=nm)
    krow[nm] = m
    out(f"  {nm}: " + L.fmt(m) + f" | 평균 {rx['n'].mean():.1f}종목")
pd.DataFrame(krow).T.to_csv(W.RES / "1_kr_rows.csv", encoding="utf-8-sig")
out.save("1_rev1_console.txt")
W.log("2단계 보완1 끝 (results/1_rev1_console.txt)")
W.touch_queue("2단계 보완1 끝")
