# -*- coding: utf-8 -*-
"""
보완 3 + 최종 (보완 2 결과를 보고 고친 것 전부) - 기준: 다음 날 체결, 동점 나눔, 시드 10개 평균, 비용 0.10%, 현금 = 3개월 국채
최종 설정: 앙상블(MLP 기본 순위 + 12개월 모멘텀 순위) 상위 3 · 변동성 역수 비중 · 10개월선 추세 필터 · 3개월 보유
 비교군도 같은 덧씌움(추세 필터+변동성 역수)을 한 모멘텀·MLP·같은 비중 -> '덧씌움 효과'와 'MLP 효과'를 나눠 봄
 1) 기간 분할: 2006~2011 / 2012~2019 / 2020~2026, 2008 제외, 2025 제외
 2) 비용 2배, 추세 기간 주변값(8·10·12개월), 상위 k 2~5
 3) 표본 밖 자산군: 미국 섹터 ETF 9개(1998-12~)에 같은 파이프라인(새로 학습한 MLP 시드 5개)
 4) 다중 검정 보정: 이 항목에서 시험한 조합 수로 수축 샤프(Deflated Sharpe)
 5) 상위 5% 달 제거, 요인 회귀, 연도별, 차트
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma_lib as L

plt = L.setup_plot()
out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


dg = L.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()


def universe(px, seeds_model, seeds=range(42, 52)):
    pm = L.month_index(px)
    nxt = pd.Series(pm.index[1:], index=pm.index[:-1])
    fwd1 = L.fwd_returns(px, 1)
    panel, _, _ = L.build_panel(px, L.fwd_returns(px, 0))
    vol = L.month_end(px.pct_change(fill_method=None).rolling(63, min_periods=50).std() * np.sqrt(252)).reindex(pm.index)
    cash_m = L.month_end(dg).reindex(pm.index).ffill() / 100 / 12
    preds = {}
    for s in seeds:
        p = os.path.join(L.WORK, f"wf_{seeds_model}_s{s}.pkl")
        if os.path.exists(p):
            preds[s] = pd.read_pickle(p).iloc[:, 0]
    pb = pd.DataFrame(preds)
    idx = pb.index
    U = dict(px=px, pm=pm, nxt=nxt, fwd1=fwd1, panel=panel, vol=vol, cash_m=cash_m, pb=pb, idx=idx,
             mom=L.xs_rank(panel["ret12"].reindex(idx)), mlp=L.xs_rank(pb.mean(axis=1)),
             avail=panel["ret12"].reindex(idx).notna().unstack("asset").reindex(columns=list(px.columns)))
    return U


def mk(U, score, k=3, hold=3, trend=False, ivol=False, trend_m=10):
    w = L.w_topk_tie(score, k, assets=list(U["px"].columns))
    if ivol:
        w = L.w_invvol(w, U["vol"])
    if trend:
        w = L.w_trend(w, U["pm"], trend_m)
    return L.w_hold(w, hold) if hold > 1 else w


def run(U, w, cost=0.001):
    r, to, _ = L.port(w, U["fwd1"], cost=cost, cash_m=U["cash_m"], next_idx=U["nxt"])
    return r, to


U = universe(L.load_px(), "base")
P(f"[자산배분 10개] 시드 {U['pb'].shape[1]}개, {U['idx'].get_level_values('date').min().date()}~{U['idx'].get_level_values('date').max().date()}")
ens = U["mlp"] + U["mom"]
cfg = dict(trend=True, ivol=True)
FINAL = "최종: 앙상블 · 추세필터+변동성역수 · 3개월보유"
rets, tos, wts = {}, {}, {}


def add(name, w, cost=0.001, UU=None):
    UU = UU or U
    r, to = run(UU, w, cost)
    rets[name], tos[name], wts[name] = r, to, w
    return r


add(FINAL, mk(U, ens, **cfg))
add("모멘텀 · 추세필터+변동성역수 · 3개월보유", mk(U, U["mom"], **cfg))
add("모멘텀 · 추세필터+변동성역수 · 매달", mk(U, U["mom"], hold=1, **cfg))
add("MLP 기본 · 추세필터+변동성역수 · 3개월보유", mk(U, U["mlp"], **cfg))
add("앙상블 · 3개월보유 (덧씌움 없음, 보완 1 주 후보)", mk(U, ens))
add("모멘텀 · 매달 (덧씌움 없음)", mk(U, U["mom"], hold=1))
ew = L.w_ew(U["avail"].index, U["avail"])
add("10개 같은 비중", ew)
add("10개 같은 비중 · 추세필터+변동성역수", L.w_trend(L.w_invvol(ew, U["vol"]), U["pm"]))
wspy = pd.DataFrame(0.0, index=U["avail"].index, columns=L.ASSETS)
wspy["SPY"] = 1.0
add("SPY 보유", wspy)
# 60/40 (SPY 60, IEF 40 매달 맞춤) - 자산배분의 흔한 기준
w64 = pd.DataFrame(0.0, index=U["avail"].index, columns=L.ASSETS)
w64["SPY"], w64["IEF"] = 0.6, 0.4
add("60/40 (SPY 60·IEF 40)", w64)

ff = L.ff_monthly()
px = U["px"]
X = pd.DataFrame({"주식(Mkt-RF)": ff["Mkt-RF"], "규모(SMB)": ff["SMB"], "가치(HML)": ff["HML"], "모멘텀(MOM)": ff["Mom"],
                  "채권(IEF-RF)": L.month_end(px["IEF"]).pct_change() - ff["RF"],
                  "원자재(DBC-RF)": L.month_end(px["DBC"]).pct_change() - ff["RF"],
                  "금(GLD-RF)": L.month_end(px["GLD"]).pct_change() - ff["RF"]})
rows = {}
MOMO = "모멘텀 · 추세필터+변동성역수 · 3개월보유"
for k, r in rets.items():
    st = L.perf(r)
    st["월평균 회전율"] = tos[k]
    w = wts[k]
    st["거래 수"] = int((w.diff().abs() > 1e-6).sum().sum() + (w.iloc[0] > 0).sum())
    st["평균 현금"] = float((1 - w.sum(axis=1)).clip(lower=0).mean())
    st["같은비중 대비 연초과"], st["같은비중 대비 t"] = L.diff_t(r, rets["10개 같은 비중"])
    st["같은덧씌움 모멘텀 대비 연초과"], st["같은덧씌움 모멘텀 대비 t"] = L.diff_t(r, rets[MOMO])
    a, t, *_ = L.reg_alpha(r - ff["RF"].reindex(r.index), X)
    st["7요인 알파"], st["7요인 알파 t"] = a, t
    rows[k] = st
tab = pd.DataFrame(rows).T
tab.index.name = "전략"
tab.to_csv(os.path.join(L.RES, "3_최종_성과.csv"), encoding="utf-8-sig")
P("\n[최종 성과] 다음 날 체결, 비용 0.10%, 2006-02~2026-09")
P(L.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "월평균 회전율", "거래 수", "평균 현금", "같은비중 대비 연초과", "같은비중 대비 t", "같은덧씌움 모멘텀 대비 연초과", "같은덧씌움 모멘텀 대비 t", "7요인 알파", "7요인 알파 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "월평균 회전율", "평균 현금", "같은비중 대비 연초과", "같은덧씌움 모멘텀 대비 연초과", "7요인 알파"), digits=2))
a, t, cf, tv, r2, n = L.reg_alpha(rets[FINAL] - ff["RF"].reindex(rets[FINAL].index), X)
P(f"  최종 요인 노출: " + ", ".join(f"{c} {cf[c]:.2f}(t {tv[c]:.1f})" for c in X.columns) + f", R2 {r2:.2f}, 알파 {a * 100:.2f}%(t {t:.2f})")
pd.DataFrame(rets).to_csv(os.path.join(L.RES, "3_최종_월수익.csv"), encoding="utf-8-sig")
wts[FINAL].to_csv(os.path.join(L.RES, "3_최종_비중.csv"), encoding="utf-8-sig")

# 1) 기간 분할
P("\n[1) 기간 분할] 샤프 / CAGR")
periods = [("2006~2011", "2006-01-01", "2011-12-31"), ("2012~2019", "2012-01-01", "2019-12-31"), ("2020~2026", "2020-01-01", "2026-12-31"),
           ("앞 절반 2006-02~2016-05", "2006-01-01", "2016-05-31"), ("뒤 절반 2016-06~2026-09", "2016-06-01", "2026-12-31")]
prow = {}
for k in [FINAL, MOMO, "MLP 기본 · 추세필터+변동성역수 · 3개월보유", "앙상블 · 3개월보유 (덧씌움 없음, 보완 1 주 후보)", "모멘텀 · 매달 (덧씌움 없음)", "10개 같은 비중", "10개 같은 비중 · 추세필터+변동성역수", "60/40 (SPY 60·IEF 40)", "SPY 보유"]:
    r = rets[k]
    row = {}
    for lab, s, e in periods:
        st = L.perf(r[(r.index >= s) & (r.index <= e)])
        row[f"{lab} 샤프"] = st["샤프"]
        row[f"{lab} CAGR"] = st["CAGR"]
    st = L.perf(r[r.index.year != 2008])
    row["2008 제외 샤프"] = st["샤프"]
    st = L.perf(r[r.index.year != 2025])
    row["2025 제외 샤프"] = st["샤프"]
    prow[k] = row
pt = pd.DataFrame(prow).T
pt.index.name = "전략"
pt.to_csv(os.path.join(L.RES, "3_기간분할.csv"), encoding="utf-8-sig")
P(L.md_table(pt[[c for c in pt.columns if "샤프" in c]]))
P(L.md_table(pt[[c for c in pt.columns if "CAGR" in c]], pct_cols="all"))
# 기간별 최종 - 같은덧씌움 모멘텀 차이 t
for lab, s, e in periods[:3]:
    ra = rets[FINAL][(rets[FINAL].index >= s) & (rets[FINAL].index <= e)]
    rb = rets[MOMO][(rets[MOMO].index >= s) & (rets[MOMO].index <= e)]
    d, tt = L.diff_t(ra, rb)
    P(f"  {lab}: 최종 − 같은덧씌움 모멘텀 연 {d * 100:+.2f}%p (t {tt:.2f})")

# 2) 비용 2배, 추세 기간, k
P("\n[2) 비용 2배·추세 기간·상위 k] 샤프 (최종 / 같은덧씌움 모멘텀 3개월보유)")
srow = {}
for lab, kw, cost in [("기본", {}, 0.001), ("비용 0.20%", {}, 0.002), ("비용 0.30%", {}, 0.003), ("추세 8개월", dict(trend_m=8), 0.001), ("추세 12개월", dict(trend_m=12), 0.001),
                      ("상위 2", dict(k=2), 0.001), ("상위 4", dict(k=4), 0.001), ("상위 5", dict(k=5), 0.001), ("보유 1개월", dict(hold=1), 0.001), ("보유 6개월", dict(hold=6), 0.001)]:
    r1, _ = run(U, mk(U, ens, **{**cfg, **kw}), cost)
    r2_, _ = run(U, mk(U, U["mom"], **{**cfg, **kw}), cost)
    r3_, _ = run(U, mk(U, U["mlp"], **{**cfg, **kw}), cost)
    srow[lab] = {"최종(앙상블)": L.perf(r1)["샤프"], "같은덧씌움 모멘텀": L.perf(r2_)["샤프"], "같은덧씌움 MLP": L.perf(r3_)["샤프"],
                 "최종 CAGR": L.perf(r1)["CAGR"], "최종 MDD": L.perf(r1)["MDD"]}
stt = pd.DataFrame(srow).T
stt.index.name = "바꾼 것"
stt.to_csv(os.path.join(L.RES, "3_주변값.csv"), encoding="utf-8-sig")
P(L.md_table(stt, pct_cols=("최종 CAGR", "최종 MDD")))
P(f"  최종이 모멘텀보다 높은 칸: {int((stt['최종(앙상블)'] > stt['같은덧씌움 모멘텀']).sum())}/{len(stt)}")

# 시드별 최종 (시드 1개로 만든 최종 설정)
seed_sh = []
for c in U["pb"].columns:
    r, _ = run(U, mk(U, L.xs_rank(U["pb"][c]) + U["mom"], **cfg))
    seed_sh.append(L.perf(r)["샤프"])
P(f"  시드 1개로 만든 최종 설정 샤프: 평균 {np.mean(seed_sh):.3f} ± {np.std(seed_sh, ddof=1):.3f} (최소 {min(seed_sh):.3f}, 최대 {max(seed_sh):.3f}), 같은덧씌움 모멘텀 {L.perf(rets[MOMO])['샤프']:.3f} 보다 높은 시드 {sum(s > L.perf(rets[MOMO])['샤프'] for s in seed_sh)}/{len(seed_sh)}")
pd.Series(seed_sh, index=U["pb"].columns).to_csv(os.path.join(L.RES, "3_시드별_최종샤프.csv"), encoding="utf-8-sig")

# 3) 표본 밖 자산군: 섹터 ETF
P("\n[3) 표본 밖 자산군] 미국 섹터 SPDR ETF 9개 (같은 특성·같은 MLP 구조·같은 규칙, 새로 학습)")
srets = {}
try:
    S = universe(L.load_px_sector(), "sec_base", seeds=range(42, 47))
    P(f"  섹터 MLP 시드 {S['pb'].shape[1]}개, 예측 {S['idx'].get_level_values('date').min().date()}~{S['idx'].get_level_values('date').max().date()}")
    sens = S["mlp"] + S["mom"]
    for lab, sc_, kw in [("앙상블 · 추세+변동성역수 · 3개월보유", sens, cfg), ("모멘텀 · 추세+변동성역수 · 3개월보유", S["mom"], cfg), ("MLP · 추세+변동성역수 · 3개월보유", S["mlp"], cfg),
                         ("앙상블 · 3개월보유", sens, {}), ("모멘텀 · 매달", S["mom"], dict(hold=1)), ("MLP · 매달", S["mlp"], dict(hold=1)), ("앙상블 · 매달", sens, dict(hold=1))]:
        srets[lab] = run(S, mk(S, sc_, **kw))[0]
    sew = L.w_ew(S["avail"].index, S["avail"])
    srets["9개 같은 비중"] = run(S, sew)[0]
    srets["9개 같은 비중 · 추세+변동성역수"] = run(S, L.w_trend(L.w_invvol(sew, S["vol"]), S["pm"]))[0]
    spy_s = U["fwd1"]["SPY"].reindex(S["avail"].index).dropna()
    spy_s.index = pd.DatetimeIndex(S["nxt"].reindex(spy_s.index).values)
    srets["SPY 보유"] = spy_s
    srow2 = {}
    for k, r in srets.items():
        st = L.perf(r)
        st["같은비중 대비 연초과"], st["같은비중 대비 t"] = L.diff_t(r, srets["9개 같은 비중"])
        st["모멘텀(같은 규칙) 대비 t"] = L.diff_t(r, srets["모멘텀 · 추세+변동성역수 · 3개월보유"])[1]
        srow2[k] = st
    sec_tab = pd.DataFrame(srow2).T
    sec_tab.index.name = "섹터 전략"
    sec_tab.to_csv(os.path.join(L.RES, "3_표본밖_섹터.csv"), encoding="utf-8-sig")
    pd.DataFrame(srets).to_csv(os.path.join(L.RES, "3_표본밖_섹터_월수익.csv"), encoding="utf-8-sig")
    P(L.md_table(sec_tab[["CAGR", "변동성", "샤프", "MDD", "기간수", "같은비중 대비 연초과", "같은비중 대비 t", "모멘텀(같은 규칙) 대비 t"]], pct_cols=("CAGR", "변동성", "MDD", "같은비중 대비 연초과"), digits=2))
except Exception as e:
    P(f"  섹터 표본 밖 실패: {e}")

# 4) 다중 검정 보정
trial_sh = []
for f in ["1_rev1_성과전체.csv", "2_rev2_A_추세_변동성.csv"]:
    t_ = pd.read_csv(os.path.join(L.RES, f), index_col=0)
    trial_sh += list(t_["샤프"].dropna().values)
g = pd.read_csv(os.path.join(L.RES, "2_rev2_D_k_보유_샤프.csv"))
trial_sh += list(g.iloc[:, 2:].values.ravel())
trial_sh += list(pd.read_csv(os.path.join(L.RES, "0_기본_성과.csv"), index_col=0)["샤프"].values)
trial_sh = [x for x in trial_sh if np.isfinite(x)]
r = rets[FINAL]
from scipy.stats import skew, kurtosis
dsr, e_max = L.deflated_sharpe(L.perf(r)["샤프"], len(r), len(trial_sh), trial_sh, skew=float(skew(r)), kurt=float(kurtosis(r, fisher=False)))
dsr_m, _ = L.deflated_sharpe(L.perf(rets[MOMO])["샤프"], len(r), len(trial_sh), trial_sh, skew=float(skew(rets[MOMO].dropna())), kurt=float(kurtosis(rets[MOMO].dropna(), fisher=False)))
P(f"\n[4) 다중 검정 보정] 이 항목에서 시험한 조합 {len(trial_sh)}개(샤프 표준편차 {np.std(trial_sh, ddof=1):.3f}) 중 최고를 우연히 고를 때 기대 샤프 {e_max:.3f}")
P(f"  최종 샤프 {L.perf(r)['샤프']:.3f} → 수축 샤프 확률(진짜 샤프 > 0) {dsr * 100:.1f}% / 같은덧씌움 모멘텀 {dsr_m * 100:.1f}%")
P("  주의: 수축 샤프는 '0보다 큰가'를 본다. 자산배분은 같은 비중도 샤프 0.5대라, 비교 대상(같은 비중·모멘텀) 대비 차이는 위 t값·부트스트랩으로 판단.")

# 5) 상위 5% 달 제거, 연도별
r = rets[FINAL]
cut = r.quantile(0.95)
P(f"\n[5) 쏠림] 최종 월수익 상위 5% 달({int((r > cut).sum())}개, {cut * 100:.2f}% 초과) 빼면 CAGR {L.perf(r[r <= cut])['CAGR'] * 100:.2f}% (전체 {L.perf(r)['CAGR'] * 100:.2f}%), 같은덧씌움 모멘텀은 {L.perf(rets[MOMO][rets[MOMO] <= rets[MOMO].quantile(0.95)])['CAGR'] * 100:.2f}%")
wf = wts[FINAL]
contrib = {}
fw = U["fwd1"].reindex(wf.index)[L.ASSETS]
for a_ in L.ASSETS:
    contrib[a_] = float((wf[a_] * fw[a_]).sum())
P("  자산별 누적 기여(비중 x 월수익 합, 단리): " + ", ".join(f"{k} {v * 100:+.1f}%p" for k, v in sorted(contrib.items(), key=lambda x: -x[1])))
P("  자산별 평균 비중: " + ", ".join(f"{a_} {wf[a_].mean() * 100:.1f}%" for a_ in L.ASSETS) + f", 현금 {(1 - wf.sum(axis=1)).mean() * 100:.1f}%")
yk = [FINAL, MOMO, "MLP 기본 · 추세필터+변동성역수 · 3개월보유", "모멘텀 · 매달 (덧씌움 없음)", "10개 같은 비중", "60/40 (SPY 60·IEF 40)", "SPY 보유"]
yt = L.yearly({k: rets[k] for k in yk})
yt.to_csv(os.path.join(L.RES, "3_최종_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별]\n" + L.md_table(yt, pct_cols="all"))
yy = yt[FINAL] - yt[MOMO]
P(f"  최종이 같은덧씌움 모멘텀을 이긴 해 {int((yy > 0).sum())}/{len(yy)}, 같은 비중을 이긴 해 {int((yt[FINAL] > yt['10개 같은 비중']).sum())}/{len(yy)}, 60/40을 이긴 해 {int((yt[FINAL] > yt['60/40 (SPY 60·IEF 40)']).sum())}/{len(yy)}")

# 차트
def cum_plot(fname, keys, title, R=rets):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for k in keys:
        ax.plot((1 + R[k]).cumprod(), label=k, linewidth=2.0 if k.startswith("최종") else 1.1)
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}배"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(L.CH, fname), dpi=130)
    plt.close(fig)


cum_plot("1_누적수익_최종.png", [FINAL, MOMO, "모멘텀 · 매달 (덧씌움 없음)", "10개 같은 비중", "60/40 (SPY 60·IEF 40)", "SPY 보유"], "누적 수익(로그): 최종 설정과 비교군 (다음 날 체결, 비용 0.10%)")
fig, ax = plt.subplots(figsize=(11, 3.8))
for k in [FINAL, MOMO, "10개 같은 비중", "SPY 보유"]:
    c = (1 + rets[k]).cumprod()
    ax.plot(c / c.cummax() - 1, label=k, linewidth=1.6 if k.startswith("최종") else 1.0)
ax.set_title("낙폭")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(L.CH, "2_낙폭.png"), dpi=130)
plt.close(fig)
# 체결 시점 막대 (보완 1 결과)
t1 = pd.read_csv(os.path.join(L.RES, "1_rev1_성과전체.csv"), index_col=0)
bars = {}
for k in ["MLP 기본(10시드) · 매달", "앙상블(MLP기본10+모멘텀) · 매달", "릿지 기본 · 매달", "모멘텀 · 매달"]:
    bars[k] = [t1.loc[f"{k} · 월말체결 · 비용0.10%", "샤프"], t1.loc[f"{k} · 다음날체결 · 비용0.10%", "샤프"]]
bb = pd.DataFrame(bars, index=["월말 종가 체결", "다음 날 종가 체결"]).T
fig, ax = plt.subplots(figsize=(9, 4))
bb.plot.bar(ax=ax, rot=0)
ax.set_title("체결을 하루 늦추면: MLP만 샤프가 떨어짐 (비용 0.10%)")
ax.set_ylabel("샤프")
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(L.CH, "3_체결시점_샤프.png"), dpi=130)
plt.close(fig)
# 시드 흩어짐
sd = pd.read_csv(os.path.join(L.RES, "1_rev1_시드별샤프.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot([sd[c].dropna() for c in sd.columns], tick_labels=[c.replace(" · ", "\n") for c in sd.columns])
ax.axhline(t1.loc["모멘텀 · 매달 · 다음날체결 · 비용0.10%", "샤프"], color="r", ls="--", label="모멘텀 매달")
ax.set_title("시드 1개로 학습했을 때 샤프 흩어짐 (시드 10개, 다음 날 체결)")
ax.legend()
ax.tick_params(axis="x", labelsize=7)
fig.tight_layout()
fig.savefig(os.path.join(L.CH, "4_시드흩어짐.png"), dpi=130)
plt.close(fig)
# k x 보유 열지도
g2 = pd.read_csv(os.path.join(L.RES, "2_rev2_D_k_보유_샤프.csv"))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, nm in zip(axes, ["앙상블", "모멘텀", "MLP 기본"]):
    m = g2[g2["점수"] == nm].set_index("상위 k").iloc[:, 1:]
    im = ax.imshow(m.values, vmin=0.4, vmax=0.75, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels([c.replace("보유 ", "") for c in m.columns])
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels([f"상위{i}" for i in m.index])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(nm)
fig.colorbar(im, ax=axes, shrink=0.8)
fig.suptitle("상위 k x 보유 개월 샤프 (덧씌움 없음, 다음 날 체결)")
fig.savefig(os.path.join(L.CH, "5_k_보유_열지도.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
if srets:
    cum_plot("6_표본밖_섹터_누적.png", [k for k in ["앙상블 · 추세+변동성역수 · 3개월보유", "모멘텀 · 추세+변동성역수 · 3개월보유", "MLP · 매달", "모멘텀 · 매달", "9개 같은 비중", "SPY 보유"]],
             "표본 밖 자산군: 미국 섹터 ETF 9개 (다음 날 체결, 비용 0.10%)", R=srets)
# 36개월 이동 샤프 차이
d36 = (rets[FINAL] - rets[MOMO]).rolling(36).mean() * 12
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(d36, color="tab:blue")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("최종 - 같은 덧씌움 모멘텀: 36개월 이동 연초과수익")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(L.CH, "7_이동초과_모멘텀대비.png"), dpi=130)
plt.close(fig)
P("\n[차트] charts/1_누적수익_최종.png, 2_낙폭.png, 3_체결시점_샤프.png, 4_시드흩어짐.png, 5_k_보유_열지도.png, 6_표본밖_섹터_누적.png, 7_이동초과_모멘텀대비.png")

with open(os.path.join(L.RES, "3_rev3_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료] results/3_rev3_console.txt")
