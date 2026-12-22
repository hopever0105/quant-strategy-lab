# -*- coding: utf-8 -*-
"""보완 2: (가) 가짜 난수 대신 '그럴듯한' 실제 지표 20개(코스피 월간 타이밍)에서 학습 최고 고르기 → 이후
(나) 종목을 쌓은 횡단면: 종목마다 가짜 신호 20개 vs 다음 달 종목 수익 순위 상관(IC), 실제 신호(1개월 반전·12-1 모멘텀)와 비교."""
import numpy as np, pandas as pd
from scipy import stats
import lib as L

m = L.monthly()
k = m["ksm"]; kp = (1 + k.fillna(0)).cumprod()
ew = m["ewm"]; rm = m["rm"]; cm = m["cm"]
F = {}
for n in (1, 3, 6, 9, 12): F[f"코스피 {n}개월 수익"] = kp.pct_change(n)
for n in (3, 6, 10, 12): F[f"코스피/{n}개월 평균"] = kp / kp.rolling(n).mean() - 1
for n in (3, 6, 12): F[f"코스피 {n}개월 변동성"] = k.rolling(n).std()
F["변동성 3/12개월 비"] = k.rolling(3).std() / k.rolling(12).std()
spr = (ew - k)
for n in (1, 3, 12): F[f"동일가중-코스피 {n}개월"] = spr.rolling(n).sum()
ma10 = cm.rolling(10).mean()
F["10개월선 위 종목 비율"] = (cm > ma10).where(cm.notna() & ma10.notna()).mean(axis=1)
F["종목 수익 흩어짐"] = rm.std(axis=1)
F["상승 종목 비율"] = (rm > 0).where(rm.notna()).mean(axis=1)
F["코스피 12-1 모멘텀"] = kp.shift(1).pct_change(11)
X = pd.DataFrame(F)
print("지표 수:", X.shape[1])
# 그달 초에 아는 값 = 전월 말 값
Xs = X.shift(1)
y = L.target()
tr, te = slice(*L.TRAIN), slice(*L.TEST)
rows = []
for c in X.columns:
    a_tr = Xs[c][tr]; a_te = Xs[c][te]
    rows.append(dict(지표=c, 학습상관=a_tr.corr(y[tr]), 이후상관=a_te.corr(y[te])))
T = pd.DataFrame(rows)
# 매매: 학습 기간 평균보다 크면(부호 맞춤) 보유 — 기준값도 학습 기간에서만
def strat(c, sgn):
    mu = Xs[c][tr].mean()
    sig = sgn * (Xs[c] - mu)
    s = sig[L.TRAIN[0]:L.TEST[1]].values
    yy = y[L.TRAIN[0]:L.TEST[1]].values
    r = pd.Series(L.timing_returns(s, yy), index=y[L.TRAIN[0]:L.TEST[1]].index)
    return r
srs = []
for i, c in enumerate(X.columns):
    sg = np.sign(T.loc[i, "학습상관"]); r = strat(c, sg)
    T.loc[i, "학습샤프"] = L.perf(r[tr])["샤프"]; T.loc[i, "이후샤프"] = L.perf(r[te])["샤프"]
    srs.append(T.loc[i, "학습샤프"] / np.sqrt(12))
T["학습순위"] = T["학습상관"].abs().rank(ascending=False).astype(int)
T = T.sort_values("학습순위"); T.to_csv(L.RES / "3_보완2_실제지표20.csv", index=False, encoding="utf-8-sig")
print(T.round(3).to_string(index=False))
best = T.iloc[0]
r = strat(best["지표"], np.sign(best["학습상관"]))
pr, sr0, dsr = L.deflated_sharpe(r[tr], np.array(srs), 20)
print(f"고른 지표: {best['지표']} 학습상관 {best['학습상관']:.3f} → 이후 {best['이후상관']:.3f}, 학습샤프 {best['학습샤프']:.2f} → 이후 {best['이후샤프']:.2f}; 학습 깎은 샤프 {dsr:.2f} (SR0 {sr0:.2f}, 확률 {pr:.3f})")
print("코스피 보유 샤프 학습/이후:", round(L.perf(y[tr])['샤프'], 2), round(L.perf(y[te])['샤프'], 2))
print(f"20개 학습상관 vs 이후상관(부호 맞춘) 순위상관: {stats.spearmanr(T['학습상관'].abs(), T['이후상관']*np.sign(T['학습상관'])).correlation:.3f}")
print(f"학습 상위 5개 이후상관(부호 맞춤) 평균 {(T['이후상관']*np.sign(T['학습상관'])).iloc[:5].mean():.3f} / 하위 15개 {(T['이후상관']*np.sign(T['학습상관'])).iloc[5:].mean():.3f}")
pd.DataFrame({"고른지표_월수익": r, "코스피": y}).to_csv(L.RES / "3_보완2_고른지표_월수익.csv", encoding="utf-8-sig")

# (나) 횡단면
fwd = rm.shift(-1)  # 다음 달 수익
rev1 = -rm; mom = cm.shift(1) / cm.shift(12) - 1
months = rm[L.TRAIN[0]:L.TEST[1]].index[:-0 or None]
rng = np.random.default_rng(5)
def ic_month(sig, ret):
    ok = sig.notna() & ret.notna()
    if ok.sum() < 100: return np.nan
    return stats.spearmanr(sig[ok], ret[ok]).correlation
res = {f"가짜{j+1:02d}": [] for j in range(20)}; res["1개월 반전"] = []; res["12-1 모멘텀"] = []; idx = []; nst = []
for d in months:
    ret = fwd.loc[d]
    if ret.notna().sum() < 100: continue
    ok = ret.notna()
    rr = ret[ok].rank().values; rr = (rr - rr.mean()) / rr.std()
    Z = rng.standard_normal((ok.sum(), 20))
    Zr = (Z - Z.mean(0)) / Z.std(0)
    ics = (Zr * rr[:, None]).mean(0)  # 정규 난수라 순위 대신 바로(근사)
    for j in range(20): res[f"가짜{j+1:02d}"].append(ics[j])
    res["1개월 반전"].append(ic_month(rev1.loc[d], ret)); res["12-1 모멘텀"].append(ic_month(mom.loc[d], ret))
    idx.append(d); nst.append(int(ok.sum()))
IC = pd.DataFrame(res, index=pd.DatetimeIndex(idx))
IC.to_csv(L.RES / "3_보완2_횡단면_월IC.csv", encoding="utf-8-sig")
print("횡단면 월 수:", len(IC), "월평균 종목 수:", int(np.mean(nst)))
out = []
for c in IC.columns:
    a, b = IC[c][tr].dropna(), IC[c][te].dropna()
    out.append(dict(신호=c, 학습IC=a.mean(), 학습t=a.mean() / a.std() * np.sqrt(len(a)), 이후IC=b.mean(), 이후t=b.mean() / b.std() * np.sqrt(len(b))))
O = pd.DataFrame(out); O.to_csv(L.RES / "3_보완2_횡단면_요약.csv", index=False, encoding="utf-8-sig")
fk = O[O["신호"].str.startswith("가짜")]
b = fk.loc[fk["학습IC"].abs().idxmax()]
sg = np.sign(b["학습IC"])
print(f"가짜 20개 횡단면: 학습 최고 |IC| {abs(b['학습IC']):.4f}(t {abs(b['학습t']):.2f}) → 이후 {sg*b['이후IC']:.4f}(t {sg*b['이후t']:.2f}); 가짜 월 IC 표준편차 {IC[fk['신호']].stack().std():.4f}, 1/√종목수 {1/np.sqrt(np.mean(nst)):.4f}")
print(O[~O["신호"].str.startswith("가짜")].round(4).to_string(index=False))
