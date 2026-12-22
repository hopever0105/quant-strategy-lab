# -*- coding: utf-8 -*-
"""보완 1: (가) 시도 수 1·5·20·100·1000 (나) 진짜 신호(IC 0.05·0.10) 1개를 가짜 20개에 섞기 (다) 자료 길이 60·120·240개월
(라) 학습·이후 바꾸기 (마) 비용 2배. 고르기는 전부 학습 구간에서만, 이후 구간은 끝에 1번."""
import numpy as np, pandas as pd
from scipy import stats
import lib as L

y = L.target()
y_tr, y_te = y[L.TRAIN[0]:L.TRAIN[1]].values, y[L.TEST[0]:L.TEST[1]].values
rows = []
# (가) 시도 수 — 큰 N은 나눠 돌림
for N in (1, 5, 20, 100, 1000):
    reps = 2000 if N <= 100 else 400
    bt, be, st, se = [], [], [], []
    for ch in range(0, reps, 100):
        M = L.run_mc(y_tr, y_te, n_sig=N, reps=min(100, reps - ch), seed=1000 * N + ch)
        bt.append(M["best_tr"]); be.append(M["best_te"]); st.append(M["sr_tr"]); se.append(M["sr_te"])
    bt, be, st, se = map(np.concatenate, (bt, be, st, se))
    z = np.abs(np.random.default_rng(7).standard_normal((200000 if N <= 100 else 5000, N))).max(axis=1).mean()
    rows.append(dict(실험="가 시도 수", 설정=f"N={N}", 반복=reps, 학습최고상관=bt.mean(), 이론값=z / np.sqrt(120),
                     이후상관=be.mean(), 학습샤프=st.mean(), 이후샤프=se.mean(), 이후상관_0_15이상=np.mean(be >= 0.15)))
    print(rows[-1], flush=True)
# (나) 진짜 신호 섞기
for ic in (0.05, 0.10):
    M = L.run_mc(y_tr, y_te, n_sig=20, reps=2000, seed=int(ic * 1000), true_ic=ic)
    picked_true = np.mean(M["pick"] == 20)
    # 진짜 신호의 학습 상관 순위(21개 중)
    rank = (np.abs(M["c_tr"]) >= np.abs(M["c_tr"][:, [20]])).sum(axis=1)
    rows.append(dict(실험="나 진짜 신호 섞기", 설정=f"IC {ic}", 반복=2000, 학습최고상관=M["best_tr"].mean(), 이론값=np.nan,
                     이후상관=M["best_te"].mean(), 학습샤프=M["sr_tr"].mean(), 이후샤프=M["sr_te"].mean(),
                     진짜가_뽑힌_비율=picked_true, 진짜_평균순위=rank.mean(), 진짜_학습상관=M["c_tr"][:, 20].mean()))
    print(rows[-1], flush=True)
# (다) 자료 길이(가짜 수익률 대신 실제 코스피: 학습 끝 2015-12 고정, 이후 120개월 고정)
yy = L.monthly()["ksm"].dropna()
for T in (60, 120, 240):
    tr = yy[:L.TRAIN[1]].values[-T:]
    M = L.run_mc(tr, y_te, n_sig=20, reps=2000, seed=T)
    rows.append(dict(실험="다 자료 길이", 설정=f"학습 {T}개월", 반복=2000, 학습최고상관=M["best_tr"].mean(),
                     이론값=np.abs(np.random.default_rng(3).standard_normal((200000, 20))).max(axis=1).mean() / np.sqrt(T),
                     이후상관=M["best_te"].mean(), 학습샤프=M["sr_tr"].mean(), 이후샤프=M["sr_te"].mean()))
    print(rows[-1], flush=True)
# (라) 학습·이후 바꾸기
M = L.run_mc(y_te, y_tr, n_sig=20, reps=2000, seed=99)
rows.append(dict(실험="라 구간 바꾸기", 설정="학습 2016~2025 → 이후 2006~2015", 반복=2000, 학습최고상관=M["best_tr"].mean(), 이론값=np.nan,
                 이후상관=M["best_te"].mean(), 학습샤프=M["sr_tr"].mean(), 이후샤프=M["sr_te"].mean()))
print(rows[-1], flush=True)
# (마) 비용 2배
old = L.COST; L.COST = 0.002
import importlib
def tr2(sig, yv, cost=0.002): return L.timing_returns.__wrapped__(sig, yv, cost) if hasattr(L.timing_returns, "__wrapped__") else None
M0 = np.load(L.WORK / "mc_base.npz")
L.COST = old
y_all = np.concatenate([y_tr, y_te])
rng = np.random.default_rng(1)  # step1 과 같은 시드로 신호 다시 만들기
S = rng.standard_normal((2000, 240, 20))
idx = np.arange(2000); pick = M0["pick"]; sgn = np.sign(M0["c_tr"][idx, pick])
ch = S[idx, :, pick] * sgn[:, None]
r2_tr = L.timing_returns(ch[:, :120], y_tr, cost=0.002); r2_te = L.timing_returns(ch[:, 120:], y_te, cost=0.002)
same = np.allclose(L.corr_cols(S[:, :120], y_tr), M0["c_tr"])
rows.append(dict(실험="마 비용 2배", 설정="0.20%", 반복=2000, 학습최고상관=M0["best_tr"].mean(), 이론값=np.nan, 이후상관=M0["best_te"].mean(),
                 학습샤프=L.sharpe(r2_tr).mean(), 이후샤프=L.sharpe(r2_te).mean()))
print("재현 확인(1단계와 같은 신호):", same, rows[-1], flush=True)
pd.DataFrame(rows).to_csv(L.RES / "2_보완1.csv", index=False, encoding="utf-8-sig")
