# -*- coding: utf-8 -*-
"""보고서용 차트 다시 그리기(내부 약칭 없는 이름). 원래 차트는 그대로 두고 charts/v2_*.png 로 새로 저장.
- v2_2_누적_원래vs칼만.png : step4_final.py 차트 2와 같은 자료(work/rets1.pkl), 제목의 'S4' → '저변동 듀얼 모멘텀'
- v2_5_정제강도.png        : step4_final.py 차트 5와 같은 자료(results/2_파라미터.csv), 'lam' → 'λ'
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dn_lib as L

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 2) 누적: 볼린저·저변동 듀얼 모멘텀 원래 vs 칼만
rets = pd.read_pickle(L.WORK / "rets1.pkl")
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, name in enumerate(["KR", "US"]):
    mk = L.market(name)
    for j, (kind, lab) in enumerate([("bb", "볼린저 하단 되돌림"), ("dm|S4 상위20%", "저변동 듀얼 모멘텀")]):
        ax = axes[i, j]
        for meth, l2, col in [("raw", "원래 가격", "#1f4e79"), ("kalman", "칼만 정제 가격", "#c00000")]:
            r = rets[f"{name}|{kind}|{meth}"]
            ax.plot(r.index, np.log10((1 + r).cumprod()), label=l2, color=col, lw=1.2)
        b = mk["bench"].loc[r.index]
        ax.plot(b.index, np.log10((1 + b).cumprod()), label=mk["bench_name"], color="#999999", lw=1.0)
        ax.set_title(f"{'한국' if name == 'KR' else '미국(생존편향 있음)'} · {lab}")
        ax.set_ylabel("누적 가치(log10)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "v2_2_누적_원래vs칼만.png", dpi=150)
plt.close(fig)

# 5) 정제 강도(λ) vs 신호
P2 = pd.read_csv(L.OUT / "2_파라미터.csv")
P2 = P2[P2["방법"].str.startswith("kalman")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, name in zip(axes, ["KR", "US"]):
    x = P2[P2["시장"] == name]
    lab = x["방법"].str.replace("kalman lam=", "λ = ")
    h1, = ax.plot(lab, x["볼린저 횡단면 t"], marker="o", label="볼린저 매일 순위 t값(왼쪽 축)", color="#1f4e79")
    h2, = ax.plot(lab, x["잡음 되돌림 t"], marker="o", label="잡음 되돌림 t값(왼쪽 축)", color="#c00000")
    ax2 = ax.twinx()
    h3, = ax2.plot(lab, x["잡음 되돌림 회전율"] * 100, marker="s", ls="--", color="#999999", label="잡음 되돌림 하루 회전율 %(오른쪽 축)")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} · 칼만 정제 강도 λ(작을수록 매끈)")
    ax.legend(handles=[h1, h2, h3], fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "v2_5_정제강도.png", dpi=150)
plt.close(fig)

# 3) 잡음 되돌림 후보 누적 롱숏(비용 전·후) — 범례의 빼기 기호를 일반 글자로
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axes, ["KR", "US"]):
    d = pd.read_pickle(L.WORK / f"cand_{name}.pkl")
    c = 0.0025 if name == "KR" else 0.001
    ax.plot(d.index, d["ls"].cumsum(), label="롱숏 비용 전", color="#1f4e79")
    ax.plot(d.index, (d["ls"] - (d["tv_t"] + d["tv_b"]) * 2 * c).cumsum(), label="롱숏 비용 뒤", color="#c00000")
    ax.plot(d.index, d["lo"].cumsum(), label="상위 10% 매수 - 동일가중, 비용 전", color="#548235")
    ax.plot(d.index, (d["lo"] - d["tv_t"] * 2 * c).cumsum(), label="상위 10% 매수 - 동일가중, 비용 뒤", color="#ed7d31")
    ax.axvline(pd.Timestamp("2013-01-01"), color="#999999", ls=":")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} · 칼만 잡음 되돌림 5일 평균 (일간 수익 누적 합)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "v2_3_잡음되돌림_누적.png", dpi=150)
plt.close(fig)

# 4) 미래정보 시연: 양쪽 웨이블릿 늦추기 — 제목의 빼기 기호를 글자로
W7 = pd.read_csv(L.OUT / "2_양쪽웨이블릿_늦추기.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, col, ttl in [(axes[0], "볼린저 t", "볼린저 하단 이탈(z 낮은 순) 매일 순위 t값"), (axes[1], "잡음 되돌림 t", "잡음 되돌림 매일 순위 t값")]:
    for name, c in [("KR", "#1f4e79"), ("US", "#c00000")]:
        x = W7[W7["시장"] == name]
        ax.plot(x["늦춘 날"].astype(str), x[col], marker="o", label="한국" if name == "KR" else "미국", color=c)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("양쪽 웨이블릿 정제가를 늦춰 쓴 날 수")
    ax.set_title(ttl)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "v2_4_미래정보_시연.png", dpi=150)
plt.close(fig)
print("저장: charts/v2_2·v2_3·v2_4·v2_5")
