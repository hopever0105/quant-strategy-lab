# -*- coding: utf-8 -*-
"""
보완 3 + 최종. 최종 규칙은 결과 보기 전(2026-11-25 04:07)에 정함 — 보완 2에서 비용 뒤가 가장 좋았던 3개월 보유 + 다음 날 체결:
  (가) 매달 말, 그날 전까지 접수된 최근 분기의 '영업이익 변화 ÷ 전년 동기 매출' 상위 20%(대상: 거래대금 3억 원 이상 보통주) 동일가중,
       다음 거래일 종가 매수, 3개월 보유(매달 1/3 묶음 교체), 편도 0.25%
  (나) (가) + 그 달 52주 고점 근처 상위 절반·시총 상위 절반 조건 (연초 분석에서 배율이 가장 컸던 조합을 매달 규칙으로)
  비교: 대상 전체 동일가중(같은 날 체결), 코스피
 1) 실제 보유 종목 수익으로 다시 계산(상장폐지·대상 탈락 종목도 마지막 가격까지), 연도별, 기간 분할, 2020·2025~2026 제외, 비용 2배
 2) 무작위 대조: 달마다 신호를 종목끼리 섞어 5분위 − 1분위 300번
 3) 요인 회귀, 데이터 검사(월간 상·하위 5달, 변동성 배수)
 4) 지금(2026-11) 조건에 맞는 종목 목록 (진행상황 할 것 4)
 5) 차트
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_lib as V  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import ohlc_panel  # noqa: E402
import data as DM  # noqa: E402

warnings.filterwarnings("ignore")
plt = V.setup_plot()
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def nw(x, lags=3):
    x = pd.Series(x).dropna()
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0])


def perf_m(r):
    r = pd.Series(r).dropna()
    cum = (1 + r).cumprod()
    return dict(CAGR=cum.iloc[-1] ** (12 / len(r)) - 1, 변동성=r.std() * np.sqrt(12), 샤프=r.mean() / r.std() * np.sqrt(12),
                MDD=(cum / cum.cummax() - 1).min())


FEAT = "분기영업이익변화_매출"
MON = pd.read_pickle(V.WORK / "monthly_v2.pkl")
o = ohlc_panel.load(log=lambda *a: None)
c = o["c"].astype("float64").where(o["c"] > 0)
days = c.index
months = sorted(MON)
entry = {t: days[days.get_loc(t) + 1] for t in months if days.get_loc(t) + 1 < len(days)}


def ret_between(codes, d0, d1):
    """d0 종가 → d1 종가. d0에 가격 있는 종목만, 중간 상장폐지면 마지막 거래 가격(정리매매 포함)"""
    codes = [x for x in codes if x in c.columns]
    i0, i1 = days.get_loc(d0), days.get_loc(d1)
    p0 = c.iloc[i0][codes]
    p1 = c.iloc[i0:i1 + 1][codes].ffill().iloc[-1]
    r = (p1 / p0 - 1)[p0.notna()]
    return r


def picks(t, extra=False):
    d = MON[t]
    s = d[FEAT].dropna()
    q = s.rank(pct=True)
    top = q[q > 0.8].index
    if extra:
        hi = d["고점대비"] >= d["고점대비"].median()
        big = d["시총"] >= d["시총"].median()
        top = [x for x in top if hi.get(x, False) and big.get(x, False)]
    return list(top)


def portfolio(extra=False, cost=0.0025, hold=3):
    rows = []
    tranches = []
    for k in range(len(months) - 1):
        t, t1 = months[k], months[k + 1]
        if t not in entry or t1 not in entry:
            continue
        new = picks(t, extra)
        tranches.append(set(new))
        live = tranches[-hold:]
        rets = []
        for tr in live:
            r = ret_between(sorted(tr), entry[t], entry[t1])
            rets.append(r.mean() if len(r) else 0.0)
        gross = np.mean(rets)
        prev = tranches[-2] if len(tranches) > 1 else set()
        turn = len(set(new) - prev) / max(len(new), 1) if prev else 1.0
        net = gross - turn * cost * 2 / hold
        U = MON[t].index
        allr = ret_between(list(U), entry[t], entry[t1]).mean()
        rows.append(dict(월=t1, 전략=net, 비용전=gross, 전체=allr, 종목수=len(new), 회전=turn))
    return pd.DataFrame(rows).set_index("월")


ks = DM.load_kospi()
A_ = portfolio(False)
B_ = portfolio(True)
A2 = portfolio(False, cost=0.005)
ksm = pd.Series({t1: ks.asof(entry[t1]) / ks.asof(entry[t]) - 1 for t, t1 in zip(months[:-1], months[1:]) if t in entry and t1 in entry})
R = pd.DataFrame({"(가) 실적 변화 상위 20% · 3개월 보유": A_["전략"], "(나) (가) + 52주 고점 근처·큰 시총": B_["전략"], "대상 전체 동일가중": A_["전체"],
                  "코스피": ksm.reindex(A_.index), "(가) 비용 편도 0.5%": A2["전략"]}).iloc[2:]   # 처음 두 달은 묶음이 덜 참
R.to_csv(V.RES / "3_최종_월수익.csv", encoding="utf-8-sig")
P(f"== 1) 최종 성과 ({R.index.min().date()} ~ {R.index.max().date()}, {len(R)}달, 월 단위) ==")
rows = []
for col in R.columns:
    d = dict(전략=col, **perf_m(R[col]))
    if col != "대상 전체 동일가중":
        mu, t = nw(R[col] - R["대상 전체 동일가중"])
        d["전체 대비 월초과"] = mu
        d["t"] = t
    rows.append(d)
d = dict(전략="(가) 평균 종목 수 / 회전", CAGR=A_["종목수"].mean(), 변동성=A_["회전"].mean())
fin = pd.DataFrame(rows).set_index("전략")
fin.to_csv(V.RES / "3_최종_성과.csv", encoding="utf-8-sig")
P(V.md(fin, pct=("CAGR", "변동성", "MDD", "전체 대비 월초과")))
P(f"(가) 묶음당 평균 {A_['종목수'].mean():.0f}종목, 월 교체 비율 {A_['회전'].iloc[1:].mean():.1%} / (나) 평균 {B_['종목수'].mean():.0f}종목, {B_['회전'].iloc[1:].mean():.1%}")
yr = R.groupby(R.index.year).apply(lambda g: (1 + g).prod() - 1)
yr.index.name = "연도"
yr.to_csv(V.RES / "3_최종_연도별.csv", encoding="utf-8-sig")
P("\n[연도별]")
P(V.md(yr, pct="all"))
P("\n[기간 분할·제외] (가)−전체 월평균(t) / (나)−전체")
for lab, msk in (("2019~2022", R.index < "2023-01-01"), ("2023~2026", R.index >= "2023-01-01"), ("2020 제외", R.index.year != 2020),
                 ("2025~2026 제외", R.index.year < 2025)):
    a, b = nw(R.loc[msk, R.columns[0]] - R.loc[msk, "대상 전체 동일가중"])
    c2, d2 = nw(R.loc[msk, R.columns[1]] - R.loc[msk, "대상 전체 동일가중"])
    P(f"  {lab}: (가) {a:+.2%}(t {b:.2f}), (나) {c2:+.2%}(t {d2:.2f}), {int(msk.sum())}달")

# ---------------------------------------------------------------- 2) 무작위 대조
P("\n== 2) 무작위 대조: 달마다 신호를 종목끼리 섞어 5분위 − 1분위 (다음 날 체결, 1개월) 300번 ==")
rng = np.random.default_rng(20261125)
real = []
for t in months:
    d = MON[t].dropna(subset=[FEAT, "r_next"])
    q = pd.qcut(d[FEAT].rank(method="first"), 5, labels=False)
    real.append(d["r_next"][q == 4].mean() - d["r_next"][q == 0].mean())
real_mu, real_t = nw(real)
sims = []
for k in range(300):
    v = []
    for t in months:
        d = MON[t].dropna(subset=[FEAT, "r_next"])
        sh = rng.permutation(d[FEAT].values)
        q = pd.qcut(pd.Series(sh, index=d.index).rank(method="first"), 5, labels=False)
        v.append(d["r_next"][q == 4].mean() - d["r_next"][q == 0].mean())
    sims.append(nw(v))
sims = pd.DataFrame(sims, columns=["mu", "t"])
sims.to_csv(V.RES / "3_무작위_섞기.csv", encoding="utf-8-sig", index=False)
P(f"실제 5분위 − 1분위 월 {real_mu:+.2%}(t {real_t:.2f}) / 무작위 300번 평균 {sims['mu'].mean():+.2%}, 95% {sims['mu'].quantile(0.95):+.2%}, 최대 {sims['mu'].max():+.2%}, "
  f"t 최대 {sims['t'].max():.2f} → 실제가 무작위보다 큰 비율 {(sims['mu'] < real_mu).mean():.1%}")

# ---------------------------------------------------------------- 3) 요인 회귀·데이터 검사
P("\n== 3) 요인 회귀 ((가)−전체, 월간) ==")
FAC = pd.read_csv(V.RES / "2_요인_월수익.csv", index_col=0, parse_dates=True)
FAC.index = [months[months.index(x) + 1] if x in months and months.index(x) + 1 < len(months) else pd.NaT for x in FAC.index]   # 요인 월(신호 월) → 수익 월
FAC = FAC[FAC.index.notna()]
for col in R.columns[:2]:
    y = (R[col] - R["대상 전체 동일가중"]).reindex(FAC.index).dropna()
    X = sm.add_constant(FAC.loc[y.index])
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    P(f"  {col}: 월 알파 {m.params['const']:+.2%}(t {m.tvalues['const']:.2f}), " + ", ".join(f"{k} {m.params[k]:+.2f}(t {m.tvalues[k]:.2f})" for k in FAC.columns) + f", R² {m.rsquared:.2f}")
for col in R.columns[:2]:
    r = R[col]
    P(f"[데이터 검사] {col} 월간 상위 5달: " + ", ".join(f"{d.strftime('%Y-%m')} {v:+.1%}" for d, v in r.nlargest(5).items()))
    P(f"[데이터 검사] {col} 월간 하위 5달: " + ", ".join(f"{d.strftime('%Y-%m')} {v:+.1%}" for d, v in r.nsmallest(5).items()))
    P(f"[데이터 검사] {col} 변동성 ÷ 코스피 {r.std() / R['코스피'].std():.2f}배, ÷ 대상 전체 {r.std() / R['대상 전체 동일가중'].std():.2f}배")

# ---------------------------------------------------------------- 4) 지금 목록
P("\n== 4) 지금(2026-11-25 기준 접수된 최근 분기, 가격은 패널 마지막 날) 조건 종목 ==")
Q = V.load_quarters()
amt20 = o["amt"].astype("float64").rolling(20, min_periods=10).mean()
tl = days[-1]
it = len(days) - 1
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("rr_data", (Path(__file__).resolve().parent / "risk_ratio_rank") / "data.py")
_rr = _iu.module_from_spec(_sp)
_sp.loader.exec_module(_rr)
info = _rr.load_info(c.columns)
common = (info["common"] & (info["market"].fillna("?") != "KONEX")).reindex(c.columns).fillna(False).values
U = c.columns[c.loc[tl].notna().values & (amt20.loc[tl] >= 3e8).values & common]
a = V.asof(Q, pd.Timestamp("2026-11-25"), codes=set(U))
mc = DM.load_mcap_kr([days[days <= pd.Timestamp("2026-09-30")][-1]]).iloc[0].reindex(U)
L = pd.DataFrame(index=U)
L["종목명"] = info["name"].reindex(U)
L["시장"] = info["market"].reindex(U)
L["섹터"] = info["sector"].reindex(U)
L["분기"] = a["분기"].reindex(U)
L[FEAT] = pd.to_numeric(a[FEAT], errors="coerce").reindex(U)
L["분기영업이익증가율"] = pd.to_numeric(a["분기영업이익증가율"], errors="coerce").reindex(U)
L["분기흑자전환"] = a["분기흑자전환"].reindex(U)
L["52주고점대비"] = c.loc[tl, U] / c.iloc[it - 251:it + 1][U].max() - 1
L["시총_9월말_억"] = mc / 1e8
L = L.dropna(subset=[FEAT])
L["실적변화_백분위"] = L[FEAT].rank(pct=True)
L["(가)"] = L["실적변화_백분위"] > 0.8
L["(나)"] = L["(가)"] & (L["52주고점대비"] >= L["52주고점대비"].median()) & (L["시총_9월말_억"] >= L["시총_9월말_억"].median())
L.sort_values(FEAT, ascending=False).to_csv(V.RES / "3_지금_조건종목.csv", encoding="utf-8-sig")
P(f"가격 마지막 날 {tl.date()}, 대상 {len(U)}종목, 실적 변화 계산된 {len(L)}종목, 가장 많은 분기 {L['분기'].value_counts().index[0]}({L['분기'].value_counts().iloc[0]}), (가) {int(L['(가)'].sum())}종목, (나) {int(L['(나)'].sum())}종목")
show = L[L["(나)"]].sort_values(FEAT, ascending=False).head(30)
P(V.md(show[["종목명", "시장", "섹터", "분기", FEAT, "분기영업이익증가율", "52주고점대비", "시총_9월말_억"]].assign(**{"시총_9월말_억": show["시총_9월말_억"].round(0)}),
       pct=(FEAT, "분기영업이익증가율", "52주고점대비")))

# ---------------------------------------------------------------- 5) 차트
G1 = pd.read_csv(V.RES / "1_D_매달_5분위.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(11, 4.8))
for k in range(1, 6):
    ax.plot((1 + G1[f"Q{k}"]).cumprod(), label=f"{k}분위" + (" (실적 변화 가장 좋음)" if k == 5 else " (가장 나쁨)" if k == 1 else ""), linewidth=2 if k in (1, 5) else 1)
ax.plot((1 + G1["전체"]).cumprod(), color="black", linestyle="--", label="대상 전체")
ax.set_title("직전 분기 '영업이익 변화 ÷ 전년 동기 매출' 5분위별 다음 달 수익 누적 (월말 신호, 동일가중)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(V.CH / "1_5분위_누적.png", dpi=130)
fig, ax = plt.subplots(figsize=(7, 4))
after = G1.index.month.isin([3, 5, 8, 11])
vals = [G1.loc[after, "Q5-Q1"].mean(), G1.loc[~after, "Q5-Q1"].mean(), G1.loc[after, "Q5-전체"].mean(), G1.loc[~after, "Q5-전체"].mean()]
ax.bar(["5분위−1분위\n공시 직후 달", "5분위−1분위\n나머지 달", "5분위−전체\n공시 직후 달", "5분위−전체\n나머지 달"], np.array(vals) * 100,
       color=["#c0392b", "#e6b0aa", "#2e86c1", "#aed6f1"])
ax.set_ylabel("월평균 (%)")
ax.set_title("분기 실적 공시 직후 달(3·5·8·11월 말 신호)에 몰리는 효과")
fig.tight_layout()
fig.savefig(V.CH / "2_공시직후_효과.png", dpi=130)
fig, ax = plt.subplots(figsize=(11, 4.8))
for col in R.columns[:4]:
    ax.plot((1 + R[col]).cumprod(), label=col, linewidth=2 if col.startswith("(") else 1.2)
ax.set_title("최종 규칙 누적 (다음 날 체결, 편도 0.25%, 상장폐지 포함)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(V.CH / "3_최종_누적.png", dpi=130)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(sims["mu"] * 100, bins=30, color="#999999")
ax.axvline(real_mu * 100, color="red", linewidth=2, label=f"실제 {real_mu:+.2%}")
ax.set_xlabel("5분위 − 1분위 월평균 (%)")
ax.set_title("신호를 무작위로 섞은 300번 vs 실제")
ax.legend()
fig.tight_layout()
fig.savefig(V.CH / "4_무작위_섞기.png", dpi=130)
R0 = pd.read_csv(V.RES / "0_배율.csv", index_col=0)
sub = R0[R0["대상"] == "섹터별 상위3"]
sub = sub[sub["5분위"].notna() & sub["1분위"].notna() & sub.index.isin(["분기영업이익변화_매출", "분기영업이익증가율", "52주고점대비", "log시총", "60일변동성", "사후_그해영업이익증가"])]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(sub.index, sub["5분위"], color="#2e86c1")
ax.axvline(1, color="black", linewidth=0.8)
ax.set_title("연초 특징 5분위(높은 쪽)의 섹터 상위3 배율 (2020~2025)")
fig.tight_layout()
fig.savefig(V.CH / "5_연초_배율.png", dpi=130)
P("\n[차트] charts_v2/1_5분위_누적.png, 2_공시직후_효과.png, 3_최종_누적.png, 4_무작위_섞기.png, 5_연초_배율.png")
open(V.RES / "3_rev3_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
