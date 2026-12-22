# -*- coding: utf-8 -*-
"""MLP 자산배분 보고서용 추가 점검 (B-22). 저장된 예측(work/wf_base_s*.pkl)만 쓰고 새로 학습하지 않음. 실제 매매 없음.
 1) 신호 뒤 며칠 늦게 사면 (0·1·2·3·5·10·15거래일)  2) 신호 다음 날 하루 몫의 기간별 값
 3) 무위험 금리를 뺀 샤프(원래 표는 무위험 0)  4) 같은 덧씌움을 SPY·60/40에 하면, 2008년을 빼면  5) 덧씌움 유무 샤프 차이의 블록 부트스트랩
실행: python step4_checks.py → results/4_*.csv"""
import os
import numpy as np
import pandas as pd
import ma_lib as L

px = L.load_px()
pm = L.month_index(px)
nxt = pd.Series(pm.index[1:], index=pm.index[:-1])
panel, _, _ = L.build_panel(px, L.fwd_returns(px, 0))
vol = L.month_end(px.pct_change(fill_method=None).rolling(63, min_periods=50).std() * np.sqrt(252)).reindex(pm.index)
cash = L.month_end(L.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()).reindex(pm.index).ffill() / 1200
pb = pd.concat([pd.read_pickle(os.path.join(L.WORK, f"wf_base_s{s}.pkl")).iloc[:, 0].rename(s) for s in range(42, 52)], axis=1)
mom, mlp = L.xs_rank(panel["ret12"].reindex(pb.index)), L.xs_rank(pb.mean(axis=1))
SC = {"MLP": mlp, "모멘텀": mom, "앙상블": mlp + mom}
save = lambda d, n: d.to_csv(os.path.join(L.RES, n), encoding="utf-8-sig")


def run(w, fwd, cost=.001):
    return L.port(w, fwd, cost=cost, cash_m=cash, next_idx=nxt)[0]


def over(w):
    return L.w_trend(L.w_invvol(w, vol), pm)


F1 = L.fwd_returns(px, 1)
# 1) 지연
rows = {}
for d in (0, 1, 2, 3, 5, 10, 15):
    f = L.fwd_returns(px, d)
    rows[d] = {k: L.perf(run(L.w_topk_tie(s, 3), f)[:"2026-08-31"])["샤프"] for k, s in SC.items()}
    rows[d].update({k + " 덧씌움 3개월보유": L.perf(run(L.w_hold(over(L.w_topk_tie(s, 3)), 3), f)[:"2026-08-31"])["샤프"] for k, s in SC.items()})
T = pd.DataFrame(rows).T.rename_axis("늦춘 거래일")
save(T, "4_지연.csv")
print(T.round(3))

# 2) 하루 몫
pos = px.index.searchsorted(pm.index, side="right")
ok = pos < len(px)
one = pd.DataFrame(np.nan, index=pm.index, columns=px.columns)
one.loc[pm.index[ok]] = px.iloc[pos[ok]].values
one = one / pm - 1
rows = []
for k, s in (("MLP", mlp), ("모멘텀", mom), ("지난 1개월 수익", L.xs_rank(panel["ret1"].reindex(pb.index)))):
    w = L.w_topk_tie(s, 3)
    a = panel["ret12"].reindex(pb.index).notna().unstack("asset").reindex(columns=px.columns).reindex(w.index).fillna(False)
    o = one.reindex(w.index)
    rest = (w == 0) & a
    d = (w * o).sum(axis=1) - o.where(rest).mean(axis=1)
    for lab, x in (("전체", d), ("2006~2011", d[:"2011"]), ("2012~2019", d["2012":"2019"]), ("2020~2026", d["2020":])):
        x = x.dropna()
        rows.append({"점수": k, "구간": lab, "월 차이": x.mean(), "t": x.mean() / x.std() * np.sqrt(len(x)), "달 수": len(x), "중앙값": x.median(), "플러스": (x > 0).mean()})
T = pd.DataFrame(rows).set_index("점수")
save(T, "4_하루몫.csv")
print(T.round(4))

# 3·4) 무위험 뺀 샤프, 단순 지수에 덧씌움
idx = L.w_topk_tie(mom, 3).index
av = panel["ret12"].reindex(pb.index).notna().unstack("asset").reindex(columns=list(px.columns))
ew = L.w_ew(av.index, av)
spy, w64 = ew * 0, ew * 0
spy["SPY"] = 1.
w64["SPY"], w64["IEF"] = .6, .4
W = {"앙상블 3개월보유": L.w_hold(L.w_topk_tie(SC["앙상블"], 3), 3), "앙상블 3개월보유 + 덧씌움": L.w_hold(over(L.w_topk_tie(SC["앙상블"], 3)), 3),
     "모멘텀 3개월보유": L.w_hold(L.w_topk_tie(mom, 3), 3), "모멘텀 3개월보유 + 덧씌움": L.w_hold(over(L.w_topk_tie(mom, 3)), 3),
     "MLP 3개월보유": L.w_hold(L.w_topk_tie(mlp, 3), 3), "MLP 3개월보유 + 덧씌움": L.w_hold(over(L.w_topk_tie(mlp, 3)), 3),
     "10개 같은 비중": ew, "10개 같은 비중 + 덧씌움": over(ew), "SPY": spy, "SPY + 추세 필터": L.w_trend(spy, pm),
     "60/40": w64, "60/40 + 추세 필터": L.w_trend(w64, pm)}
R = pd.DataFrame({k: run(w, F1) for k, w in W.items()})
save(R, "4_월수익.csv")
rf = pd.Series(cash.reindex(nxt.index).values, index=nxt.values).reindex(R.index)
sh = lambda x, f: (x - f).mean() / x.std() * np.sqrt(12)
rows = {}
for k in R:
    p = L.perf(R[k])
    m8 = R.index.year != 2008
    rows[k] = {"CAGR": p["CAGR"], "변동성": p["변동성"], "MDD": p["MDD"], "샤프(무위험 0)": p["샤프"], "샤프(무위험 뺌)": sh(R[k], rf), "2008 빼고 샤프(무위험 뺌)": sh(R[k][m8], rf[m8]),
               **{a + " 샤프": sh(R[k][b:c], rf[b:c]) for a, b, c in (("2006~2011", "2006", "2011"), ("2012~2019", "2012", "2019"), ("2020~2026", "2020", "2026"))},
               "채권 비중": W[k][["TLT", "IEF"]].sum(axis=1).mean(), "현금 비중": 1 - W[k].sum(axis=1).mean()}
T = pd.DataFrame(rows).T.rename_axis("전략")
save(T, "4_무위험뺀샤프.csv")
print("무위험 평균", rf.mean() * 12)
print(T.round(3).to_string())

# 5) 부트스트랩
rng = np.random.default_rng(20261222)
n, bl = len(R), 12
st = rng.integers(0, n, (2000, n // bl + 1))
ix = ((st[:, :, None] + np.arange(bl)) % n).reshape(2000, -1)[:, :n]
X, f = R.values, rf.values


def bs(j):
    x = X[:, j][ix]
    return (x - f[ix]).mean(axis=1) / x.std(axis=1) * np.sqrt(12)


c = list(R.columns)
rows = {}
for a, b in (("앙상블 3개월보유 + 덧씌움", "모멘텀 3개월보유 + 덧씌움"), ("앙상블 3개월보유 + 덧씌움", "앙상블 3개월보유"), ("모멘텀 3개월보유 + 덧씌움", "모멘텀 3개월보유"), ("MLP 3개월보유 + 덧씌움", "MLP 3개월보유"),
             ("10개 같은 비중 + 덧씌움", "10개 같은 비중"), ("SPY + 추세 필터", "SPY"), ("60/40 + 추세 필터", "60/40"), ("앙상블 3개월보유 + 덧씌움", "60/40")):
    d = bs(c.index(a)) - bs(c.index(b))
    rows[f"{a} − {b}"] = {"차이": sh(R[a], rf) - sh(R[b], rf), "2.5%": np.percentile(d, 2.5), "97.5%": np.percentile(d, 97.5), "차이>0": (d > 0).mean()}
T = pd.DataFrame(rows).T
save(T, "4_부트스트랩.csv")
print(T.round(3).to_string())
