# -*- coding: utf-8 -*-
"""보고서용 차트 6개 → charts/*.png"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ds_lib as S
import run_lib as RL

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C = S.CHART
daily = pd.read_pickle(S.WORK / "daily_final.pkl")

# 1 누적 수익
fig, ax = plt.subplots(figsize=(10, 5))
for k, c in [("최종", "#1f4e79"), ("같은 설정 공시 뺌", "#7f9fbf"), ("동일가중", "#999999"), ("코스피", "#c55a11")]:
    r = daily[k]
    r = r[(r.index >= "2017-01-01") & (r.index <= "2026-10-22")]
    ax.plot((1 + r).cumprod(), label=k, color=c, lw=1.6 if k == "최종" else 1.1)
ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2026-10-22"), color="#eeeeee", zorder=0)
ax.text(pd.Timestamp("2022-03-01"), ax.get_ylim()[1] * 0.95, "검증 구간(한 번만 봄)", fontsize=9)
ax.set_title("누적 수익(비용 뒤): 주가+재무+공시 모델 vs 공시 뺀 모델")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(C / "1_누적수익.png", dpi=150)
plt.close(fig)

# 2 연도별 공시 기여(IC 차)
df = S.frame()
cfg = pd.read_pickle(S.WORK / "cfg_final.pkl")["cfg"]
cpf = dict(cfg, feats=[f for f in cfg["feats"] if f not in S.DISC])
_, _, i1 = RL.run(df, "x", cfg, seg=("2017-01-01", "2026-10-23"))
_, _, i0 = RL.run(df, "x", cpf, seg=("2017-01-01", "2026-10-23"))
dl = (i1 - i0).dropna()
y = dl.groupby(dl.index.year).mean()
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(y.index.astype(str), y.values, color=["#1f4e79" if v > 0 else "#c00000" for v in y.values])
ax.axhline(0.005, ls="--", color="gray")
ax.text(0, 0.0055, "원문 기준 +0.005", fontsize=9)
ax.set_title("공시 특징을 넣었을 때 IC 변화(연도별 평균, 4주마다 표본)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(C / "2_연도별_IC차.png", dpi=150)
plt.close(fig)

# 3 이벤트 누적 초과수익 곡선
mk = S.mkt()
R = mk["R"].astype("float64")
U = mk["U"].reindex(R.index).fillna(False)
AR = R.sub(R.where(U).mean(axis=1), axis=0).values
cidx = R.index
ev = pd.read_pickle(S.WORK / "events.pkl")
pos = cidx.searchsorted(ev["dt"].values)
ci = R.columns.get_indexer(ev["code"])
path = np.stack([AR[pos + k, ci] for k in range(0, 23)], axis=1)
path = np.nan_to_num(path)
fig, ax = plt.subplots(figsize=(9, 5))
for nm, m, c in [("좋은 공시(+1)", ev["s"].values > 0, "#1f4e79"), ("나쁜 공시(-1)", ev["s"].values < 0, "#c00000"),
                 ("희석 공시", ev["dil"].values > 0, "#c55a11"), ("0점 공시", ev["s"].values == 0, "#999999")]:
    car = path[m].mean(0).cumsum()
    ax.plot(range(23), car * 100, label=f"{nm} {m.sum():,}건", color=c)
ax.axvline(1, ls=":", color="gray")
ax.text(1.2, ax.get_ylim()[0] * 0.9 if ax.get_ylim()[0] < 0 else 0.1, "다음 날 종가(첫 진입 가능)", fontsize=9)
ax.set_xlabel("접수일(0)부터 거래일")
ax.set_ylabel("누적 초과수익(%)")
ax.set_title("공시 뒤 누적 초과수익(건 평균, 유니버스 동일가중 차감, 2015~2026)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(C / "3_이벤트_누적초과.png", dpi=150)
plt.close(fig)

# 4 종류별 반응
e = pd.read_csv(S.OUT / "1b_이벤트.csv")
e = e[e["묶음"].str.startswith("종류:")].copy()
e["이름"] = e["묶음"].str.replace("종류: ", "")
e = e.sort_values("car21")
fig, ax = plt.subplots(figsize=(10, 9))
yy = np.arange(len(e))
ax.barh(yy - 0.2, e["ar1"] * 100, height=0.4, label="다음 날(t1)", color="#7f9fbf")
ax.barh(yy + 0.2, e["car21"] * 100, height=0.4, label="표류 t2~t22", color="#1f4e79")
ax.set_yticks(yy)
ax.set_yticklabels(e["이름"], fontsize=8)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("초과수익(%)")
ax.set_title("공시 종류별 반응(건수 300 이상 상위 30종)")
ax.legend()
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(C / "4_종류별_반응.png", dpi=150)
plt.close(fig)

# 5 SHAP 묶음 비중
imp = pd.read_csv(S.OUT / "5_중요도.csv").set_index("특징")["SHAP 평균|값|"]
grp = {"주가": S.PRICE, "재무": S.FIN, "공시": S.DISC, "시장 국면": ["mkt_tr", "mkt_v60", "mkt_r21"]}
sh = pd.Series({g: imp.reindex(v).sum() for g, v in grp.items()})
sh = sh / sh.sum()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(sh.index, sh.values * 100, color=["#7f9fbf", "#9dc3e6", "#c00000", "#bfbfbf"])
for i, v in enumerate(sh.values):
    ax.text(i, v * 100 + 1, f"{v:.1%}", ha="center")
ax.set_ylabel("SHAP 평균|값| 비중(%)")
ax.set_title("최종 모델 특징 묶음별 중요도(2021년까지 학습, 2022~ 예측)")
fig.tight_layout()
fig.savefig(C / "5_SHAP_묶음.png", dpi=150)
plt.close(fig)

# 6 회차별 학습 샤프
rows = []
m1 = pd.read_csv(S.OUT / "1_모델.csv")
for _, r in m1[m1["설정"].isin(["주가", "주가+재무", "주가+재무+공시"])].iterrows():
    rows.append(("1회차", r["설정"], r["샤프"]))
for i, nm in [(2, "보완 1"), (3, "보완 2"), (4, "보완 3")]:
    t = pd.read_csv(S.OUT / f"{i}_시도.csv")
    t = t[(t["시도 수에 셈"] == True) & ~t["설정"].astype(str).str.startswith("기준")]  # noqa: E712
    for _, r in t.iterrows():
        rows.append((nm, r["설정"], r["샤프"]))
x = pd.DataFrame(rows, columns=["회차", "설정", "학습 샤프"])
fig, ax = plt.subplots(figsize=(10, 5))
cols = {"1회차": "#bfbfbf", "보완 1": "#9dc3e6", "보완 2": "#7f9fbf", "보완 3": "#1f4e79"}
ax.bar(range(len(x)), x["학습 샤프"], color=[cols[c] for c in x["회차"]])
ax.set_xticks(range(len(x)))
ax.set_xticklabels(x["설정"], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("학습 구간(2017~2021) 샤프")
ax.set_title(f"시도 {len(x)}개의 학습 샤프(채택 문턱 +0.05)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(C / "6_회차별_학습샤프.png", dpi=150)
plt.close(fig)
print("차트 6개 저장")
