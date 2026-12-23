# -*- coding: utf-8 -*-
"""차트 + 보충(검증 구간 앞/뒤 반, 전체 시도 수로 다시 깎은 샤프, 기본 단계 평가 수 합)."""
import numpy as np, pandas as pd
from lib import *
plt = setup_plot()
D = daily(); eqs = pd.read_pickle(WORK / "final_eq.pkl"); base = pd.read_pickle(WORK / "base_detail.pkl")
rl = pd.read_csv(RES / "rounds_log.csv")
nm = {"kospi": "코스피", "spy": "SPY(미국)", "ew": "한국 동일가중(거래 불가 참고)"}
sup = []
for m in ("kospi", "spy"):
    e = eqs[m]; idx = e["idx"]; rf = D[m]["rf"].values
    n_base = int(base[m]["ga"]["평가수"].sum())
    n_tot = n_base + int(rl.loc[0, "후보_평가수"]) + int(rl.loc[1, "후보_평가수"]) + 1178 if m == "kospi" else None
    g = pd.read_pickle(WORK / f"grid_{m}.pkl")
    ex = e["ga"] - rf
    mt = (idx >= TRAIN[0]) & (idx <= TRAIN[1])
    row = dict(시장=m, 기본단계_평가수합=n_base)
    for a, b in (("2016-01-01", "2020-12-31"), ("2021-01-01", "2026-12-31")):
        mm = (idx >= a) & (idx <= b)
        row[f"GA {a[:4]}~{b[:4]}"] = float(sharpe(ex[mm])); row[f"보유 {a[:4]}~{b[:4]}"] = float(sharpe((e["bh"] - rf)[mm]))
        row[f"50/200 {a[:4]}~{b[:4]}"] = float(sharpe((e["d50"] - rf)[mm]))
    if n_tot:
        pr, sr0, dsr = deflated_sharpe(ex[mt], g["학습"].values, n_tot); row.update(전체시도수=n_tot, 깎은샤프_학습_전체시도=dsr, DSR확률=pr, SR0=sr0)
    sup.append(row)
    # 차트1 격자 학습 vs 검증
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(g["학습"], g["검증"], s=2, alpha=0.15, color="#4a6fa5")
    b = e["best"]; gb = g[(g.s == b[0]) & (g.l == b[1]) & (g.x == b[2])]
    ax.scatter(gb["학습"], gb["검증"], s=80, color="#d1495b", label=f"유전 알고리즘 대표 규칙 {tuple(int(v) for v in b)}")
    ax.axhline(sharpe((e["bh"] - rf)[(idx >= TEST[0])]), color="gray", ls="--", label="검증 구간 매수 후 보유")
    ax.set_xlabel("학습 구간(2001~2015) 샤프"); ax.set_ylabel("검증 구간(2016~) 샤프"); ax.set_title(f"{nm[m]}: 규칙 68,640개의 학습 vs 검증 샤프"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CH / f"grid_train_vs_test_{m}.png", dpi=140); plt.close(fig)
    # 차트2 검증 구간 누적
    mm = idx >= TEST[0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, s, c in (("유전 알고리즘 규칙", e["ga"], "#d1495b"), ("50/200일선", e["d50"], "#edae49"), ("매수 후 보유", e["bh"], "#4a6fa5")):
        ax.plot(idx[mm], np.cumprod(1 + np.nan_to_num(s[mm])), label=lab, color=c)
    ax.set_title(f"{nm[m]}: 검증 구간(2016~) 누적 성과"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(CH / f"test_equity_{m}.png", dpi=140); plt.close(fig)
# 차트3 진화 곡선(씨앗 0, 최종 진화)
fig, ax = plt.subplots(figsize=(7, 4))
for m, c in (("kospi", "#d1495b"), ("spy", "#4a6fa5")):
    h = np.array(eqs[m]["hist"]); ax.plot(h[:, 0], h[:, 1], color=c, label=f"{nm[m]} 세대 최고"); ax.plot(h[:, 0], h[:, 2], color=c, ls=":", label=f"{nm[m]} 세대 중앙")
ax.set_xlabel("세대"); ax.set_ylabel("적합도(이웃 평균 학습 샤프)"); ax.set_title("유전 알고리즘 진화 곡선(씨앗 0)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CH / "ga_convergence.png", dpi=140); plt.close(fig)
# 차트4 학습 최고 → 검증 하락(진짜 vs 가짜 자료)
E = pd.read_csv(RES / "final_extra.csv")
fig, ax = plt.subplots(figsize=(7, 4)); w = 0.2; xs = np.arange(2)
cols = [("씨앗10_학습샤프평균", "진짜 자료 학습"), ("씨앗10_검증샤프평균", "진짜 자료 검증"), ("가짜_학습최고샤프_평균", "섞은 자료 학습 최고"), ("가짜_검증샤프_평균", "섞은 자료 검증")]
for i, (c, lab) in enumerate(cols):
    ax.bar(xs + (i - 1.5) * w, E.set_index("시장").loc[["kospi", "spy"], c], w, label=lab)
ax.set_xticks(xs); ax.set_xticklabels([nm["kospi"], nm["spy"]]); ax.set_ylabel("샤프"); ax.set_title("학습 구간 최고 규칙의 샤프는 섞은 자료에서도 나온다"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(CH / "real_vs_shuffled.png", dpi=140); plt.close(fig)
S = pd.DataFrame(sup); S.to_csv(RES / "supplement.csv", index=False, encoding="utf-8-sig"); print(S.round(3).T.to_string())
for m in ("kospi", "spy"):
    print(m, "연도별"); print(pd.read_csv(RES / f"yearly_{m}.csv", index_col=0).round(3).to_string())
