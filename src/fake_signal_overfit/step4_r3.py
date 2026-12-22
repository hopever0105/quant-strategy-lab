# -*- coding: utf-8 -*-
"""보완 3: 바로잡는 방법이 가짜를 걸러내고 진짜는 남기나.
(가) 통과 기준: 보통 t>2 / 시도 수 보정(본페로니 20개) / t>3(하비·류·주) / 디플레이티드 확률 ≥0.95 — 가짜만 20개일 때(오탐) vs 진짜 IC 0.10·0.20이 섞였을 때(검출)
(나) 학습 안에서 다시 나누기: 2006~2010에서 고르고 2011~2015에서 같은 방향(t>1)일 때만 채택 → 이후
(다) 실제 지표 20개 롤링 재선정: 매년 직전 120개월로 다시 1등을 고름 → 2016~2025."""
import numpy as np, pandas as pd
from scipy import stats
import lib as L

y = L.target(); tr, te = slice(*L.TRAIN), slice(*L.TEST)
y_tr, y_te = y[tr].values, y[te].values
T1 = len(y_tr)
tcrit_bonf = stats.t.ppf(1 - 0.05 / 2 / 20, T1 - 2)
def tval(r, n): return r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
rows = []
for lab, ic in (("가짜 20개만", None), ("가짜 20 + 진짜 IC 0.10", 0.10), ("가짜 20 + 진짜 IC 0.20", 0.20)):
    M = L.run_mc(y_tr, y_te, n_sig=20, reps=2000, seed=777 if ic is None else int(ic * 7000), true_ic=ic)
    t = tval(M["best_tr"], T1)
    K = M["c_tr"].shape[1]
    dsr = np.array([L.deflated_sharpe(pd.Series(M["r_tr"][i]), M["sr_all_tr"][i] / np.sqrt(12), K)[0] for i in range(2000)])
    true_pick = (M["pick"] == 20) if ic is not None else np.zeros(2000, bool)
    for nm, ok in (("t>2", t > 2), (f"본페로니 t>{tcrit_bonf:.2f}", t > tcrit_bonf), ("t>3", t > 3), ("디플레이티드 ≥0.95", dsr >= 0.95)):
        rows.append(dict(경우=lab, 기준=nm, 통과비율=ok.mean(), 통과중_진짜비율=(true_pick & ok).sum() / max(ok.sum(), 1),
                         통과한것_이후상관=M["best_te"][ok].mean() if ok.any() else np.nan, 통과못한것_이후상관=M["best_te"][~ok].mean()))
R = pd.DataFrame(rows); R.to_csv(L.RES / "4_보완3_기준별.csv", index=False, encoding="utf-8-sig"); print(R.round(3).to_string(index=False))

# (나) 학습 안에서 다시 나누기
rng = np.random.default_rng(42)
for lab, ic in (("가짜만", None), ("진짜 IC 0.10 섞음", 0.10)):
    M = L.run_mc(y_tr, y_te, n_sig=20, reps=2000, seed=4242 if ic is None else 4343, true_ic=ic)
    # run_mc 신호를 다시 만들 수 없으니 같은 시드로 직접 재생성
    r2 = np.random.default_rng(4242 if ic is None else 4343)
    S = r2.standard_normal((2000, 240, 20))
    if ic is not None:
        yy = np.concatenate([y_tr, y_te]); z = (yy - yy.mean()) / yy.std(); e = r2.standard_normal((2000, 240))
        S = np.concatenate([S, (ic * z + np.sqrt(1 - ic ** 2) * e)[..., None]], axis=-1)
    a, b = S[:, :60], S[:, 60:120]
    ca = L.corr_cols(a, y_tr[:60]); cb = L.corr_cols(b, y_tr[60:])
    idx = np.arange(2000); p = np.abs(ca).argmax(1); sg = np.sign(ca[idx, p])
    conf = tval(cb[idx, p] * sg, 60) > 1.0
    cte = L.corr_cols(S[:, 120:], y_te)[idx, p] * sg
    tp = (p == 20) if ic is not None else np.zeros(2000, bool)
    print(f"[나] {lab}: 확인 통과 {conf.mean():.3f}, 통과 중 진짜 {((tp & conf).sum()/max(conf.sum(),1)):.3f}, 통과 이후상관 {cte[conf].mean():.4f} / 탈락 이후상관 {cte[~conf].mean():.4f}")

# (다) 실제 지표 20개 롤링 재선정(매년 1월, 직전 120개월)
Xs = L.features()
assert Xs.shape[1] == 20
yfull = L.monthly()["ksm"]
out, picks = [], []
for yr in range(2016, 2026):
    end = pd.Timestamp(f"{yr-1}-12-31"); start = end - pd.DateOffset(months=120) + pd.offsets.MonthEnd(0)
    Xw, yw = Xs[start:end], yfull[start:end]
    cs = Xw.corrwith(yw); c = cs.abs().idxmax(); sg = np.sign(cs[c]); mu = Xw[c].mean()
    sig = sg * (Xs[c][f"{yr}-01-01":f"{yr}-12-31"] - mu)
    yy = yfull[f"{yr}-01-01":f"{yr}-12-31"]
    out.append(pd.Series((sig.values > 0) * yy.values, index=yy.index)); picks.append(dict(연도=yr, 고른지표=c, 학습상관=cs[c]))
r = pd.concat(out)
pos = (r != 0).astype(float)
r = r - L.COST * pos.diff().abs().fillna(pos.iloc[0])
P = pd.DataFrame(picks); P.to_csv(L.RES / "4_보완3_롤링재선정.csv", index=False, encoding="utf-8-sig")
print(P.round(3).to_string(index=False))
pf, ph = L.perf(r), L.perf(yfull[te])
print("[다] 롤링 재선정 2016~2025:", {k: round(v, 3) for k, v in pf.items()}, "/ 코스피 보유:", {k: round(v, 3) for k, v in ph.items()})
ex = r - yfull[te]
print(f"[다] 보유 대비 월 초과 평균 {ex.mean()*100:.3f}%, t {ex.mean()/ex.std()*np.sqrt(len(ex)):.2f}")
pd.DataFrame({"롤링재선정": r, "코스피": yfull[te]}).to_csv(L.RES / "4_보완3_롤링_월수익.csv", encoding="utf-8-sig")
