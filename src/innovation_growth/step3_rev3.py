# -*- coding: utf-8 -*-
"""2-19 캐시 우드 보완 3(최종). 실제 매매 없음. KRX 요청 없음.
보완점(보완 2 결과를 보고):
 1) 혁신 업종 동일가중 대비로도 남는가(업종 효과를 빼고 성장·R&D 고르기의 몫): 혁신 업종 전체 동일가중 회귀 알파.
 2) 소수 종목 의존을 모든 격자 설정에서: 기여 상위 5% 종목 제외 뒤 6요인 알파 분포. NVDA 하나만 빼기.
 3) 블록 부트스트랩(63일 블록, 1,000번): 기본·업종+R&D만의 SPY 대비 초과가 0보다 클 확률.
 4) 최종 연도별 표와 차트(누적 가치, 금리 국면별 초과, 격자 앞·뒤, 기여 상위 종목).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import cw_lib as W
A = W.A

out = W.Out()
W.touch_queue("4단계 보완3 실행 중")
ff = A.ff6()
S = W.us_panel()
START = pd.Timestamp("2011-10-01")
plt = W.plt


def run_us(P, extra=None):
    nm = P.get("name", "x")
    bk = W.us_books(S, P, extra=extra)
    r, rec = A.follow(bk, nm)
    return r[r.index > START], bk


r0, bk0 = run_us({"name": "기본"})
rr, bkr = run_us({"name": "R&D만", "rev": None})
ri, _ = run_us({"name": "업종전체", "rev": None, "rnd": None})
rf = A.rf_daily(r0.index)
B = W.bench_us(r0.index)
spy = B["SPY"]


def reg_alpha(y, x):
    d = pd.concat([y - rf, x - rf], axis=1).dropna()
    d.columns = ["y", "x"]
    m = sm.OLS(d["y"], sm.add_constant(d["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return m.params["const"] * 252, m.tvalues["const"], m.params["x"]


out("[1) 혁신 업종 동일가중 대비 알파]")
for nm, r in [("기본", r0), ("업종 + R&D만", rr)]:
    a, t, b = reg_alpha(r, ri)
    out(f"  {nm}: 혁신 업종 전체 동일가중 대비 알파 {a:+.1%}(t {t:+.2f}, β {b:.2f})")
a, t, b = reg_alpha(ri, spy)
out(f"  (참고) 혁신 업종 동일가중의 SPY 대비 알파 {a:+.1%}(t {t:+.2f}, β {b:.2f})")


def contrib(bk, nm):
    keys = sorted(bk)
    cc = {}
    for i, k in enumerate(keys):
        f, b, _ = bk[k]
        t1 = bk[keys[i + 1]][0] if i + 1 < len(keys) else A.adj("SPY").index[-1]
        w = b[nm]
        for t in w.index:
            s = A.adj(t)
            if s is None or len(s[:f]) == 0:
                continue
            cc[t] = cc.get(t, 0.0) + (s[:t1].iloc[-1] / s[:f].iloc[-1] - 1) / len(w)
    return pd.Series(cc).sort_values(ascending=False)


out("[2) 소수 종목 의존 — 격자 12개 모두 기여 상위 5% 종목 제외]")
rows = []
for rv in (50, 70, 85):
    for rd in (None, 50, 70, 85):
        nm = f"성장{rv}·R&D{rd if rd else '없음'}"
        P = {"name": nm, "rev": rv, "rnd": rd}
        r, bk = run_us(P)
        cs = contrib(bk, nm)
        top = list(cs.index[:max(1, int(round(len(cs) * 0.05)))])
        rx, _ = run_us(P, extra=lambda g, top=top: ~g.index.isin(top))
        a1 = A.ff_alpha(r, ff)
        a2 = A.ff_alpha(rx, ff)
        rows.append(dict(설정=nm, 알파=a1["FF6알파"], t=a1["FF6t"], 제외종목=",".join(top), 제외후알파=a2["FF6알파"], 제외후t=a2["FF6t"],
                         제외후CAGR=(1 + rx).prod() ** (252 / len(rx)) - 1))
        out(f"  {nm}: 6요인 {a1['FF6알파']:+.1%}(t {a1['FF6t']:+.2f}) → 상위 5%({','.join(top)}) 제외 {a2['FF6알파']:+.1%}(t {a2['FF6t']:+.2f})")
G = pd.DataFrame(rows)
G.to_csv(W.RES / "3_us_grid_top5.csv", index=False, encoding="utf-8-sig")
out(f"  제외 뒤 알파 플러스 {int((G['제외후알파'] > 0).sum())}/12, 평균 {G['제외후알파'].mean():+.1%}")
rn, _ = run_us({"name": "NVDA제외"}, extra=lambda g: g.index != "NVDA")
an = A.ff_alpha(rn, ff)
out(f"  기본에서 NVDA만 빼기: CAGR {(1 + rn).prod() ** (252 / len(rn)) - 1:+.1%}, 6요인 {an['FF6알파']:+.1%}(t {an['FF6t']:+.2f})")
W.touch_queue("4단계 보완3 격자 끝")

out("[3) 블록 부트스트랩 63일·1,000번]")
rng = np.random.default_rng(7)
for nm, r in [("기본", r0), ("업종 + R&D만", rr)]:
    ex = (r - spy).dropna().values
    n = len(ex)
    nb = int(np.ceil(n / 63))
    sims = []
    for _ in range(1000):
        st = rng.integers(0, n - 63, nb)
        x = np.concatenate([ex[s:s + 63] for s in st])[:n]
        sims.append(x.mean() * 252)
    sims = np.array(sims)
    out(f"  {nm}: SPY 대비 연 {ex.mean() * 252:+.1%}, 부트스트랩 5~95% {np.percentile(sims, 5):+.1%}~{np.percentile(sims, 95):+.1%}, 0보다 클 확률 {(sims > 0).mean():.1%}")

# 최종 표
fin = {"캐시우드 기본": r0, "업종 + R&D만": rr, "혁신 업종 동일가중": ri, "SPY": spy, "QQQ": B["QQQ"], "RSP": B["RSP"]}
rowsf = {}
for nm, r in fin.items():
    m = A.metrics(r, rf, spy)
    m.update(A.ff_alpha(r, ff))
    rowsf[nm] = m
    out(f"  [최종] {nm}: CAGR {m['CAGR']:+.1%} | MDD {m['MDD']:+.1%} | 샤프 {m['샤프']:.2f} | 변동성 {m['변동성']:.1%} | SPY 대비 {m['초과CAGR']:+.1%} | 이긴 해 {m['이긴 해']} | 6요인 {m['FF6알파']:+.1%}(t {m['FF6t']:+.2f})")
pd.DataFrame(rowsf).T.to_csv(W.RES / "3_final.csv", encoding="utf-8-sig")
Y = A.yearly(fin)
out(Y.to_string(float_format=lambda v: f"{v:+.1%}"))
Y.to_csv(W.RES / "3_final_yearly.csv", encoding="utf-8-sig")

# 차트
fig, ax = plt.subplots(figsize=(9, 5))
for nm in ["캐시우드 기본", "업종 + R&D만", "혁신 업종 동일가중", "SPY", "QQQ"]:
    ax.plot((1 + fin[nm]).cumprod(), label=nm)
ax.set_ylabel("누적 가치(시작 = 1)")
ax.set_title("고성장·고R&D·혁신 업종 바스켓 vs 지수 (S&P500 그 시점 구성, 2011-10~2026-11)")
ax.legend()
fig.tight_layout()
fig.savefig(W.CH / "us_nav.png", dpi=150)
plt.close(fig)

reg, lvl, ch = W.rate_regime_us(r0.index)
ex = r0 - spy
labs, vals = [], []
for nm, mm in [("하락·<3%", (reg == 0) & (lvl < 3)), ("하락·≥3%", (reg == 0) & (lvl >= 3)), ("상승·<3%", (reg == 1) & (lvl < 3)),
               ("상승·≥3%", (reg == 1) & (lvl >= 3))]:
    labs.append(nm)
    vals.append(ex[mm].mean() * 252 * 100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(labs, vals, color=["tab:green" if v > 0 else "tab:red" for v in vals])
ax.axhline(0, color="gray", lw=0.8)
ax.set_ylabel("SPY 대비 연 초과(%)")
ax.set_title("10년 금리 1년 변화·수준별 바스켓 초과수익")
fig.tight_layout()
fig.savefig(W.CH / "us_rate_regime.png", dpi=150)
plt.close(fig)

Go = pd.read_csv(W.RES / "2_us_grid_oos.csv")
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(Go["앞알파"] * 100, Go["뒤알파"] * 100)
for _, r in Go.iterrows():
    ax.annotate(r["설정"], (r["앞알파"] * 100, r["뒤알파"] * 100), fontsize=7)
ax.set_xlabel("2011-10~2018 6요인 알파(%)")
ax.set_ylabel("2019~2026 6요인 알파(%)")
ax.set_title("기준 격자 12개: 앞에서 좋던 설정이 뒤에서도 좋은가")
fig.tight_layout()
fig.savefig(W.CH / "us_grid_oos.png", dpi=150)
plt.close(fig)

cs = contrib(bk0, "기본")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(cs.index[:15], cs.values[:15])
ax.set_ylabel("분기 수익 × 비중 합")
ax.set_title("기본 바스켓 수익 기여 상위 15종목")
plt.setp(ax.get_xticklabels(), rotation=45)
fig.tight_layout()
fig.savefig(W.CH / "us_contrib_top.png", dpi=150)
plt.close(fig)
out.save("3_rev3_console.txt")
W.log("4단계 보완3 끝 (results/3_rev3_console.txt, charts 4개)")
W.touch_queue("4단계 보완3 끝, 결과기록 작성 중")
