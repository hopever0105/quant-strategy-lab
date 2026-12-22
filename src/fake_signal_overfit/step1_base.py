# -*- coding: utf-8 -*-
"""1단계 기본: 코스피 월수익 vs 가짜 신호 20개, 학습 120개월에서 최고 고르기 → 이후 120개월. 2,000번 반복."""
import numpy as np, pandas as pd
import lib as L

y = L.target()
y_tr, y_te = y[L.TRAIN[0]:L.TRAIN[1]].values, y[L.TEST[0]:L.TEST[1]].values
print("학습", len(y_tr), "개월 / 이후", len(y_te), "개월, 표준오차 1/√120 =", round(1 / np.sqrt(len(y_tr)), 4))
hold_tr, hold_te = L.perf(pd.Series(y_tr)), L.perf(pd.Series(y_te))
print(f"코스피 보유 샤프 학습 {hold_tr['샤프']:.2f} / 이후 {hold_te['샤프']:.2f}")

# 대표 1회(시드 0) — 그래프 1장용
M1 = L.run_mc(y_tr, y_te, reps=1, seed=0)
tab = pd.DataFrame({"신호": [f"가짜{k+1:02d}" for k in range(20)],
                    "학습 상관": M1["c_tr"][0], "이후 상관": M1["c_te"][0]})
tab.to_csv(L.RES / "1_대표1회_신호20개.csv", index=False, encoding="utf-8-sig")
p = M1["pick"][0]
print(f"대표 1회: 고른 신호 가짜{p+1:02d}, 학습 상관 {M1['best_tr'][0]:.3f} → 이후 {M1['best_te'][0]:.3f}; 학습 샤프 {M1['sr_tr'][0]:.2f} → 이후 {M1['sr_te'][0]:.2f}")
pr, sr0, dsr = L.deflated_sharpe(pd.Series(M1["r_tr"][0]), M1["sr_all_tr"][0] / np.sqrt(12), 20)
print(f"대표 1회 학습 디플레이티드: 확률 {pr:.3f}, SR0 {sr0:.2f}, 깎은 샤프 {dsr:.2f}")
rt = L.perf(pd.Series(M1["r_tr"][0])); re_ = L.perf(pd.Series(M1["r_te"][0]))
print("대표 1회 학습 성과:", {k: round(v, 3) for k, v in rt.items()})
print("대표 1회 이후 성과:", {k: round(v, 3) for k, v in re_.items()})

M = L.run_mc(y_tr, y_te, reps=2000, seed=1)
def q(a): return dict(평균=a.mean(), 중앙=np.median(a), 하위5=np.percentile(a, 5), 상위95=np.percentile(a, 95))
rows = []
for nm, a in [("학습 최고 상관", M["best_tr"]), ("이후 상관", M["best_te"]), ("학습 샤프", M["sr_tr"]), ("이후 샤프", M["sr_te"]),
              ("학습 샤프-보유", M["sr_tr"] - hold_tr["샤프"]), ("이후 샤프-보유", M["sr_te"] - hold_te["샤프"])]:
    rows.append(dict(항목=nm, **q(a)))
S = pd.DataFrame(rows); S.to_csv(L.RES / "1_몬테카를로2000.csv", index=False, encoding="utf-8-sig")
print(S.round(3).to_string(index=False))
print(f"학습 최고 상관 ≥0.15 비율 {np.mean(M['best_tr']>=0.15):.3f}, 이후 상관 >0 비율 {np.mean(M['best_te']>0):.3f}, 이후 상관 ≥0.15 비율 {np.mean(M['best_te']>=0.15):.3f}")
print(f"학습 샤프 > 보유 비율 {np.mean(M['sr_tr']>hold_tr['샤프']):.3f} / 이후 샤프 > 보유 비율 {np.mean(M['sr_te']>hold_te['샤프']):.3f}")
# 학습 상관 → 이후 상관 관계(고른 정도가 이후를 예측하나)
print(f"학습 최고 상관과 이후 상관의 상관: {np.corrcoef(M['best_tr'], M['best_te'])[0,1]:.3f}")
# 2,000번 각각 디플레이티드
d = [L.deflated_sharpe(pd.Series(M["r_tr"][i]), M["sr_all_tr"][i] / np.sqrt(12), 20) for i in range(2000)]
d = np.array(d)
print(f"2,000번 학습 디플레이티드 확률 ≥0.95 비율 {np.mean(d[:,0]>=0.95):.3f}, 깎은 샤프 평균 {d[:,2].mean():.2f}, 원래 학습 샤프 평균 {M['sr_tr'].mean():.2f}")
np.savez(L.WORK / "mc_base.npz", **{k: v for k, v in M.items()})
