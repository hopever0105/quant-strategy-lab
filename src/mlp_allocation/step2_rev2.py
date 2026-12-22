# -*- coding: utf-8 -*-
"""
보완 2 (보완 1 결과를 보고 고친 것 전부) - 기준: 다음 날 체결, 동점 나눔, 시드 10개 평균, 비용 0.10%
 A) 추세 필터: 고른 자산이 10개월 이동평균 아래면 그 몫은 현금(3개월 국채) - 2008·2022 같은 동반 하락 대비
 B) 변동성 역수 비중: 고른 3개 안에서 최근 63일 변동성 역수로 나눔
 C) A + B
 D) 상위 k 주변값 2·3·4·5, 보유 개월 주변값 1·2·3·4·6
 E) 앙상블 무게: MLP 순위 x w + 모멘텀 순위 x (1-w), w = 0·0.25·0.5·0.75·1
 F) 모멘텀 특성(ret12) 뺀 MLP: MLP가 모멘텀을 다시 배운 것뿐인지, 모멘텀과 다른 정보를 주는지
 G) 거시 MLP 시드 10개: 1-3의 거시 모델 부진이 시드 운인지
 H) 블록 부트스트랩(12개월 블록, 2,000번): 주 후보 - 모멘텀, 주 후보 - 같은 비중 샤프 차이의 신뢰구간
입력: work/wf_{base,rank,nomom,macro}_s42~51.pkl
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma_lib as L

out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


px = L.load_px()
pm = L.month_index(px)
nxt = pd.Series(pm.index[1:], index=pm.index[:-1])
fwd1 = L.fwd_returns(px, 1)
panel, xmac, xid = L.build_panel(px, L.fwd_returns(px, 0))
SEEDS = list(range(42, 52))
dg = L.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()
cash_m = L.month_end(dg).reindex(pm.index).ffill() / 100 / 12
vol = L.month_end(px.pct_change(fill_method=None).rolling(63, min_periods=50).std() * np.sqrt(252)).reindex(pm.index)


def load_seeds(model):
    d = {}
    for s in SEEDS:
        p = os.path.join(L.WORK, f"wf_{model}_s{s}.pkl")
        if os.path.exists(p):
            d[s] = pd.read_pickle(p).iloc[:, 0]
    return pd.DataFrame(d)


pb = load_seeds("base")
pr = load_seeds("rank")
pn = load_seeds("nomom")
pmac = load_seeds("macro")
P(f"[예측] 시드 수: 기본 {pb.shape[1]}, 순위정답 {pr.shape[1]}, 모멘텀 뺀 {pn.shape[1]}, 거시 {pmac.shape[1]}")
idx = pb.index
mom = L.xs_rank(panel["ret12"].reindex(idx))
mlp = L.xs_rank(pb.mean(axis=1))
avail = panel["ret12"].reindex(idx).notna().unstack("asset").reindex(columns=L.ASSETS)


def run(w, cost=0.001, fwd=fwd1):
    r, to, _ = L.port(w, fwd, cost=cost, cash_m=cash_m, next_idx=nxt)
    return r, to


def make_w(score, k=3, hold=3, trend=False, ivol=False):
    w = L.w_topk_tie(score, k)
    if ivol:
        w = L.w_invvol(w, vol)
    if trend:
        w = L.w_trend(w, pm)
    return L.w_hold(w, hold) if hold > 1 else w


rets, rows = {}, {}


def add(name, w, cost=0.001):
    r, to = run(w, cost)
    rets[name] = r
    st = L.perf(r)
    st["월평균 회전율"] = to
    st["평균 현금 비중"] = float((1 - w.sum(axis=1)).clip(lower=0).mean())
    rows[name] = st
    return r


ens = mlp + mom
MAIN = "앙상블(MLP기본10+모멘텀) · 3개월보유"
add(MAIN, make_w(ens))
add("모멘텀 · 매달", make_w(mom, hold=1))
add("모멘텀 · 3개월보유", make_w(mom))
add("MLP 기본(10시드) · 매달", make_w(mlp, hold=1))
ew = L.w_ew(avail.index, avail)
add("10개 같은 비중", ew)
wspy = pd.DataFrame(0.0, index=avail.index, columns=L.ASSETS)
wspy["SPY"] = 1.0
add("SPY 보유", wspy)

# A~C
for lab, kw in (("추세필터", dict(trend=True)), ("변동성역수", dict(ivol=True)), ("추세필터+변동성역수", dict(trend=True, ivol=True))):
    add(f"{MAIN} · {lab}", make_w(ens, **kw))
    add(f"모멘텀 · 매달 · {lab}", make_w(mom, hold=1, **kw))
    add(f"모멘텀 · 3개월보유 · {lab}", make_w(mom, **kw))
    add(f"MLP 기본(10시드) · 매달 · {lab}", make_w(mlp, hold=1, **kw))
add("10개 같은 비중 · 추세필터", L.w_trend(ew, pm))
add("10개 같은 비중 · 변동성역수", L.w_invvol(ew, vol))
add("10개 같은 비중 · 추세필터+변동성역수", L.w_trend(L.w_invvol(ew, vol), pm))

tabA = pd.DataFrame(rows).T
tabA.index.name = "전략"
for k in tabA.index:
    tabA.loc[k, "같은비중 대비 연초과"], tabA.loc[k, "같은비중 대비 t"] = L.diff_t(rets[k], rets["10개 같은 비중"])
    tabA.loc[k, "모멘텀 대비 연초과"], tabA.loc[k, "모멘텀 대비 t"] = L.diff_t(rets[k], rets["모멘텀 · 매달"])
tabA = tabA.sort_values("샤프", ascending=False)
tabA.to_csv(os.path.join(L.RES, "2_rev2_A_추세_변동성.csv"), encoding="utf-8-sig")
P("\n[A~C 추세 필터·변동성 역수] 다음 날 체결, 비용 0.10%, 현금 = 3개월 국채")
P(L.md_table(tabA[["CAGR", "변동성", "샤프", "MDD", "월평균 회전율", "평균 현금 비중", "같은비중 대비 연초과", "같은비중 대비 t", "모멘텀 대비 연초과", "모멘텀 대비 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "월평균 회전율", "평균 현금 비중", "같은비중 대비 연초과", "모멘텀 대비 연초과"), digits=2))

# D) 상위 k, 보유 개월
grid = {}
for sname, s in (("앙상블", ens), ("모멘텀", mom), ("MLP 기본", mlp)):
    for k in (2, 3, 4, 5):
        for h in (1, 2, 3, 4, 6):
            r, to = run(make_w(s, k=k, hold=h))
            grid[(sname, k, h)] = L.perf(r)["샤프"]
g = pd.Series(grid).unstack(2)
g.index.names = ["점수", "상위 k"]
g.columns = [f"보유 {c}개월" for c in g.columns]
g.to_csv(os.path.join(L.RES, "2_rev2_D_k_보유_샤프.csv"), encoding="utf-8-sig")
P("\n[D) 상위 k x 보유 개월 샤프]")
gg = g.reset_index()
gg.index = gg["점수"] + " · 상위" + gg["상위 k"].astype(str)
gg = gg.drop(columns=["점수", "상위 k"])
gg.index.name = "점수 · k"
P(L.md_table(gg))
for sname in ("앙상블", "모멘텀", "MLP 기본"):
    sub = g.loc[sname]
    P(f"  {sname}: 20칸 샤프 평균 {sub.values.mean():.3f}, 최소 {sub.values.min():.3f}, 최대 {sub.values.max():.3f}")
d_ens_mom = (g.loc["앙상블"] - g.loc["모멘텀"]).values
P(f"  앙상블 - 모멘텀 (같은 칸 20개): 평균 {d_ens_mom.mean():+.3f}, 앙상블이 이긴 칸 {int((d_ens_mom > 0).sum())}/20")

# E) 앙상블 무게
P("\n[E) 앙상블 무게] 점수 = MLP 순위 x w + 모멘텀 순위 x (1-w), 상위 3, 3개월 보유 / 매달")
erow = {}
for wgt in (0.0, 0.25, 0.5, 0.75, 1.0):
    s = mlp * wgt + mom * (1 - wgt)
    r3, to3 = run(make_w(s))
    r1, to1 = run(make_w(s, hold=1))
    erow[f"w={wgt:.2f}"] = {"3개월보유 샤프": L.perf(r3)["샤프"], "3개월보유 CAGR": L.perf(r3)["CAGR"], "매달 샤프": L.perf(r1)["샤프"], "매달 CAGR": L.perf(r1)["CAGR"]}
et = pd.DataFrame(erow).T
et.index.name = "MLP 무게"
et.to_csv(os.path.join(L.RES, "2_rev2_E_앙상블무게.csv"), encoding="utf-8-sig")
P(L.md_table(et, pct_cols=("3개월보유 CAGR", "매달 CAGR")))

# F) 모멘텀 특성 뺀 MLP, G) 거시 10시드
P("\n[F·G) 특성 바꾼 MLP (시드 10개 평균)]")
frow = {}


def ic_stats(score):
    f = panel["fwd"].reindex(score.index)
    df = pd.DataFrame({"s": score, "f": f}).dropna()
    ics = df.groupby(level="date").apply(lambda g: g["s"].corr(g["f"], method="spearman") if len(g) >= 5 else np.nan).dropna()
    return ics.mean(), ics.mean() / ics.std() * np.sqrt(len(ics))


for lab, pp in (("MLP 기본", pb), ("MLP 순위정답", pr), ("MLP 모멘텀특성뺌", pn), ("MLP 거시", pmac)):
    if pp.shape[1] == 0:
        P(f"  {lab}: 예측 없음 (건너뜀)")
        continue
    s = L.xs_rank(pp.mean(axis=1)).reindex(idx)
    r1, _ = run(make_w(s, hold=1))
    r3, _ = run(make_w(s))
    re1, _ = run(make_w(s + mom, hold=1))
    re3, _ = run(make_w(s + mom))
    ic, ict = ic_stats(s)
    corr_mom = pd.concat([s, mom], axis=1).dropna().groupby(level="date").apply(lambda g: g.iloc[:, 0].corr(g.iloc[:, 1], method="spearman")).mean()
    seed_sh = [L.perf(run(make_w(L.xs_rank(pp[c]).reindex(idx), hold=1))[0])["샤프"] for c in pp.columns]
    frow[lab] = {"시드 수": pp.shape[1], "IC": ic, "IC t": ict, "모멘텀과 순위상관": corr_mom, "단독 매달 샤프": L.perf(r1)["샤프"], "단독 3개월보유 샤프": L.perf(r3)["샤프"],
                 "+모멘텀 매달 샤프": L.perf(re1)["샤프"], "+모멘텀 3개월보유 샤프": L.perf(re3)["샤프"],
                 "시드1개 매달 샤프 평균": np.mean(seed_sh), "시드1개 매달 샤프 표준편차": np.std(seed_sh, ddof=1)}
    rets[f"{lab}(10시드) · 매달"] = r1
    rets[f"앙상블({lab}10+모멘텀) · 3개월보유"] = re3
ic_m, ict_m = ic_stats(mom)
frow["모멘텀(비교)"] = {"시드 수": 0, "IC": ic_m, "IC t": ict_m, "모멘텀과 순위상관": 1.0, "단독 매달 샤프": rows["모멘텀 · 매달"]["샤프"], "단독 3개월보유 샤프": rows["모멘텀 · 3개월보유"]["샤프"]}
ft = pd.DataFrame(frow).T
ft.index.name = "모델"
ft.to_csv(os.path.join(L.RES, "2_rev2_FG_특성바꾼MLP.csv"), encoding="utf-8-sig")
P(L.md_table(ft))

# I) 다음 날 정답으로 학습한 MLP + 하루 효과 진단
pd1 = load_seeds("base_d1")
P(f"\n[I) 다음 날 체결 정답으로 다시 학습한 MLP] 시드 {pd1.shape[1]}개")
if pd1.shape[1] > 0:
    s_d1 = L.xs_rank(pd1.mean(axis=1)).reindex(idx)
    irow = {}
    for lab, s in (("MLP 기본(월말 정답)", mlp), ("MLP 기본(다음날 정답)", s_d1)):
        for rn, hh in (("매달", 1), ("3개월보유", 3)):
            r, to = run(make_w(s, hold=hh))
            re, _ = run(make_w(s + mom, hold=hh))
            irow[f"{lab} · {rn}"] = {"단독 샤프": L.perf(r)["샤프"], "단독 CAGR": L.perf(r)["CAGR"], "+모멘텀 샤프": L.perf(re)["샤프"], "+모멘텀 CAGR": L.perf(re)["CAGR"], "회전율": to}
            rets[f"{lab} · {rn}"] = r
            rets[f"앙상블({lab}+모멘텀) · {rn}"] = re
    it = pd.DataFrame(irow).T
    it.index.name = "모델 · 규칙"
    it.to_csv(os.path.join(L.RES, "2_rev2_I_다음날정답.csv"), encoding="utf-8-sig")
    P(L.md_table(it, pct_cols=("단독 CAGR", "+모멘텀 CAGR", "회전율")))
# 하루 효과: 월말 종가 -> 다음 거래일 종가 수익률을 점수 상위 3 vs 나머지로 비교
pos = px.index.searchsorted(pm.index, side="right")
okp = pos < len(px.index)
day1 = pd.DataFrame(np.nan, index=pm.index, columns=L.ASSETS)
day1.loc[pm.index[okp]] = (px.iloc[pos[okp]].values / pm.loc[pm.index[okp]].values - 1)
P("\n[하루 효과 진단] 신호 월말 종가 → 다음 거래일 종가 수익률: 점수 상위 3개 평균 − 나머지 평균 (월 평균, %)")
for lab, s in (("MLP 기본(10시드)", mlp), ("모멘텀", mom), ("ret1(지난 1개월 수익) 순위", L.xs_rank(panel["ret1"].reindex(idx)))):
    w = L.w_topk_tie(s, 3)
    d1 = day1.reindex(w.index)
    top = (w * d1).sum(axis=1) / w.sum(axis=1)
    rest = ((1 - (w > 0)) * d1).sum(axis=1) / (1 - (w > 0)).where(d1.notna(), 0).sum(axis=1)
    dd = (top - rest).dropna()
    P(f"  {lab}: {dd.mean() * 100:+.3f}%/월 (t {dd.mean() / dd.std() * np.sqrt(len(dd)):.2f}, {len(dd)}개월) → 연 {dd.mean() * 1200:+.2f}%p 가 '신호 종가에 바로 사야' 얻는 몫")

# H) 블록 부트스트랩
P("\n[H) 블록 부트스트랩] 12개월 블록, 2,000번, 샤프 차이")
rng = np.random.default_rng(7)


def boot_diff(a, b, n=2000, block=12):
    df = pd.concat([a, b], axis=1).dropna().values
    T = len(df)
    nb = int(np.ceil(T / block))
    out_ = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in st])[:T]
        x = df[ix]
        sh = x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(12)
        out_.append(sh[0] - sh[1])
    out_ = np.array(out_)
    return np.percentile(out_, 2.5), np.percentile(out_, 97.5), float((out_ > 0).mean())


hrow = {}
for a, b in ((MAIN, "모멘텀 · 매달"), (MAIN, "모멘텀 · 3개월보유"), (MAIN, "10개 같은 비중"), ("MLP 기본(10시드) · 매달", "모멘텀 · 매달"),
             (f"{MAIN} · 추세필터", f"모멘텀 · 3개월보유 · 추세필터"), (f"{MAIN} · 추세필터", MAIN)):
    lo, hi, pp_ = boot_diff(rets[a], rets[b])
    hrow[f"{a} − {b}"] = {"샤프 차이": L.perf(rets[a])["샤프"] - L.perf(rets[b])["샤프"], "95% 하한": lo, "95% 상한": hi, "차이>0 비율": pp_}
ht = pd.DataFrame(hrow).T
ht.index.name = "비교"
ht.to_csv(os.path.join(L.RES, "2_rev2_H_부트스트랩.csv"), encoding="utf-8-sig")
P(L.md_table(ht, pct_cols=("차이>0 비율",)))

# 연도별 (주요)
yk = [MAIN, f"{MAIN} · 추세필터", f"{MAIN} · 추세필터+변동성역수", "모멘텀 · 매달", "모멘텀 · 3개월보유 · 추세필터", "10개 같은 비중", "10개 같은 비중 · 추세필터", "SPY 보유"]
yt = L.yearly({k: rets[k] for k in yk})
yt.to_csv(os.path.join(L.RES, "2_rev2_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별]\n" + L.md_table(yt, pct_cols="all"))
pd.DataFrame(rets).to_csv(os.path.join(L.RES, "2_rev2_월수익.csv"), encoding="utf-8-sig")

with open(os.path.join(L.RES, "2_rev2_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료] results/2_rev2_console.txt")
