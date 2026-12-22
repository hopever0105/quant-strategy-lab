# -*- coding: utf-8 -*-
"""
보완 3 + 최종 (보완 2 결과를 보고 고친 것 전부) - 기준: 다음 날 체결, 편도 0.05%, 현금 이자
최종 비교: (가) CNN 최종 = 200일선 + CNN(시드 5 평균, 표본 밖 문턱 0.8)  (나) 모델 없는 최종 = SPY 20일 변동성이 그날 전까지 확장 창 80% 분위를 넘으면 현금
 1) 표본 밖 대상: IEV(유럽)·EEM(신흥국) 급락을 같은 CNN(시드 3)으로 - AUC, 매매
 2) 표본 밖 기간: 모델 없는 규칙은 학습이 없으니 SPY 1994~2011(CNN 이전 기간)에 그대로 적용
 3) 기간 분할 2012~2016 / 2017~2021 / 2022~2026, 2020·2025 제외, 비용 0.10·0.20%
 4) 다중 검정: 이 항목에서 본 규칙 수로 수축 샤프
 5) 차트
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hm_lib as H

plt = H.setup_plot()
out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


px = H.load_px()


def load_runs(name, seeds):
    r = {}
    for s in seeds:
        p = os.path.join(H.WORK, f"cnn_{name}_s{s}.pkl")
        if os.path.exists(p):
            r[s] = pickle.load(open(p, "rb"))
    return r


def hi_q(sc, dates, q=0.8):
    s = pd.Series(np.asarray(sc, dtype=float), index=dates)
    return (s > s.expanding(250).quantile(q).shift(1)).values


def universe(target, name, seeds):
    D = H.build(px, target)
    dates = D["dates"]
    rr = load_runs(name, seeds)
    cnn = pd.DataFrame({s: r["prob"] for s, r in rr.items()}).rank(pct=True).mean(axis=1)
    test = dates[cnn.notna().values]
    idx = np.isin(dates, test)
    r_t = D["ret"][target]
    vol20 = r_t.rolling(20).std().reindex(dates)
    above = (px[target] > px[target].rolling(200).mean()).reindex(dates).fillna(False).values
    return dict(D=D, dates=dates, cnn=cnn, test=test, idx=idx, r=r_t, vol20=vol20, above=above, n=len(rr), cash=H.cash_daily(test))


def run(U, hold, cost=0.0005):
    h = np.asarray(hold, dtype=float)[U["idx"]]
    return H.bt(h, U["r"], U["test"], cost=cost, delay=1, cash=U["cash"])


U = universe("SPY", "base", [42, 43, 44, 45, 46])
d = U["dates"]
vix = H.load_vix(d)
rules = {
    "SPY 보유": np.ones(len(d)),
    "200일선 위에서만": U["above"],
    "(가) CNN 최종: 200일선 + CNN 위험 낮을 때만": U["above"] & ~hi_q(U["cnn"], d),
    "CNN 위험 낮을 때만(200일선 없음)": ~hi_q(U["cnn"], d),
    "(나) 모델 없는 최종: 20일 변동성 낮을 때만": ~hi_q(U["vol20"], d),
    "VIX 낮을 때만": ~hi_q(vix, d),
    "변동성 맞춤(목표 12%)": np.clip(0.12 / (U["vol20"] * np.sqrt(252)), 0, 1).fillna(0).values,
}
rets, rows = {}, {}
for k, h in rules.items():
    r, inm, ntr = run(U, h)
    rets[k] = r
    rows[k] = {**H.perf(r), "평균 비중": inm, "매매 횟수": ntr}
tab = pd.DataFrame(rows).T
tab.index.name = "전략 (SPY, 2012-01~2026-10, 다음 날 체결, 편도 0.05%, 현금 이자)"
for k in tab.index:
    tab.loc[k, "SPY 대비 연초과"], tab.loc[k, "SPY 대비 t"] = H.diff_t(rets[k], rets["SPY 보유"])
    tab.loc[k, "200일선 대비 연초과"], tab.loc[k, "200일선 대비 t"] = H.diff_t(rets[k], rets["200일선 위에서만"])
tab.to_csv(os.path.join(H.RES, "3_최종_성과.csv"), encoding="utf-8-sig")
P("[최종 성과]")
P(H.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "평균 비중", "매매 횟수", "SPY 대비 연초과", "SPY 대비 t", "200일선 대비 연초과", "200일선 대비 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "평균 비중", "SPY 대비 연초과", "200일선 대비 연초과"), digits=3))
pd.DataFrame(rets).to_csv(os.path.join(H.RES, "3_최종_일수익.csv"), encoding="utf-8-sig")

# 3) 기간 분할·제외·비용
P("\n[기간 분할·제외·비용] 샤프 (MDD)")
per = [("2012~2016", "2012-01-01", "2016-12-31"), ("2017~2021", "2017-01-01", "2021-12-31"), ("2022~2026", "2022-01-01", "2026-12-31")]
prow = {}
for k in rules:
    r = rets[k]
    row = {}
    for lab, s, e in per:
        st = H.perf(r[(r.index >= s) & (r.index <= e)])
        row[f"{lab} 샤프"] = st["샤프"]
        row[f"{lab} MDD"] = st["MDD"]
    row["2020 제외 샤프"] = H.perf(r[r.index.year != 2020])["샤프"]
    row["2025 제외 샤프"] = H.perf(r[r.index.year != 2025])["샤프"]
    row["비용 0.10% 샤프"] = H.perf(run(U, rules[k], 0.001)[0])["샤프"]
    row["비용 0.20% 샤프"] = H.perf(run(U, rules[k], 0.002)[0])["샤프"]
    prow[k] = row
pt = pd.DataFrame(prow).T
pt.index.name = "전략"
pt.to_csv(os.path.join(H.RES, "3_기간분할.csv"), encoding="utf-8-sig")
P(H.md_table(pt, pct_cols=tuple(c for c in pt.columns if "MDD" in c)))

# 1) 표본 밖 대상
P("\n[표본 밖 대상] 같은 그림·같은 CNN으로 IEV·EEM 급락(5일 안 −3%) 예측 (시드 3, 2012~)")
orow = {}
for tgt, nm in (("IEV", "iev"), ("EEM", "eem")):
    V = universe(tgt, nm, [42, 43, 44])
    if V["n"] == 0:
        P(f"  {tgt}: 예측 없음")
        continue
    Dv = V["D"]
    mk = V["idx"] & Dv["has_y"]
    orow[f"{tgt} AUC"] = {"시드 수": V["n"], "급락 비율": Dv["y"][mk].mean(), "CNN": roc_auc_score(Dv["y"][mk], V["cnn"].values[mk]),
                          "20일 변동성": roc_auc_score(Dv["y"][mk], V["vol20"].values[mk]), "VIX": roc_auc_score(Dv["y"][mk], H.load_vix(V["dates"]).values[mk])}
    for lab, h in ((f"{tgt} 보유", np.ones(len(V["dates"]))), (f"{tgt} 200일선 위에서만", V["above"]), (f"{tgt} 200일선 + CNN", V["above"] & ~hi_q(V["cnn"], V["dates"])),
                   (f"{tgt} 20일 변동성 낮을 때만", ~hi_q(V["vol20"], V["dates"]))):
        r, inm, ntr = run(V, h)
        rets[lab] = r
        st = H.perf(r)
        orow[lab] = {"샤프": st["샤프"], "CAGR": st["CAGR"], "MDD": st["MDD"], "평균 비중": inm}
ot = pd.DataFrame(orow).T
ot.index.name = "대상 · 규칙"
ot.to_csv(os.path.join(H.RES, "3_표본밖_대상.csv"), encoding="utf-8-sig")
P(H.md_table(ot, pct_cols=("급락 비율", "CAGR", "MDD", "평균 비중")))

# 2) 표본 밖 기간 (모델 없는 규칙만, SPY 1994~2011)
P("\n[표본 밖 기간] 모델 없는 규칙을 SPY 1994-01~2011-12 에 (CNN 학습 전 기간, 문턱은 그날 전까지 확장 분위)")
spy = px["SPY"]
rs = spy.pct_change(fill_method=None)
dd = spy.index
v20 = rs.rolling(20).std()
ab = (spy > spy.rolling(200).mean()).values
hv = (v20 > v20.expanding(250).quantile(0.8).shift(1)).values
vx = H.load_vix(dd)
hvx = (vx > vx.expanding(250).quantile(0.8).shift(1)).values
per2 = dd[(dd >= "1994-01-01") & (dd <= "2011-12-31")]
id2 = np.isin(dd, per2)
c2 = H.cash_daily(per2)
lrow = {}
for lab, h in (("SPY 보유", np.ones(len(dd))), ("200일선 위에서만", ab), ("20일 변동성 낮을 때만", ~hv), ("VIX 낮을 때만", ~hvx),
               ("변동성 맞춤(목표 12%)", np.clip(0.12 / (v20 * np.sqrt(252)), 0, 1).fillna(0).values), ("200일선 + 20일 변동성", ab & ~hv)):
    r, inm, ntr = H.bt(np.asarray(h, float)[id2], rs, per2, cost=0.0005, delay=1, cash=c2)
    rets[f"1994~2011 {lab}"] = r
    st = H.perf(r)
    lrow[lab] = {"CAGR": st["CAGR"], "변동성": st["변동성"], "샤프": st["샤프"], "MDD": st["MDD"], "평균 비중": inm, "매매 횟수": ntr}
lt = pd.DataFrame(lrow).T
lt.index.name = "규칙 (SPY 1994~2011)"
lt.to_csv(os.path.join(H.RES, "3_표본밖_기간_1994_2011.csv"), encoding="utf-8-sig")
P(H.md_table(lt, pct_cols=("CAGR", "변동성", "MDD", "평균 비중")))

# 4) 다중 검정
trials = []
for f in ["1_rev1_성과.csv", "2_rev2_성과.csv"]:
    trials += list(pd.read_csv(os.path.join(H.RES, f), index_col=0)["샤프"].dropna().values)
trials += list(pd.read_csv(os.path.join(H.RES, "0_기본_성과.csv"), index_col=0)["샤프"].dropna().values)
from scipy.stats import skew, kurtosis
fin = rets["(나) 모델 없는 최종: 20일 변동성 낮을 때만"]
dsr, emax = H.M.deflated_sharpe(H.perf(fin)["샤프"], len(fin), len(trials), trials, skew=float(skew(fin)), kurt=float(kurtosis(fin, fisher=False)), ppy=252)
spy_r = rets["SPY 보유"]
dsr_s, _ = H.M.deflated_sharpe(H.perf(spy_r)["샤프"], len(spy_r), len(trials), trials, skew=float(skew(spy_r)), kurt=float(kurtosis(spy_r, fisher=False)), ppy=252)
P(f"\n[다중 검정] 시험한 규칙 {len(trials)}개(샤프 표준편차 {np.std(trials, ddof=1):.3f}) → 최고를 우연히 고를 때 기대 샤프 {emax:.3f}. 변동성 규칙 샤프 {H.perf(fin)['샤프']:.3f} 수축 샤프 확률 {dsr * 100:.1f}%, SPY 보유 {dsr_s * 100:.1f}%")

# 연도별
yk = ["SPY 보유", "200일선 위에서만", "(가) CNN 최종: 200일선 + CNN 위험 낮을 때만", "(나) 모델 없는 최종: 20일 변동성 낮을 때만", "VIX 낮을 때만", "변동성 맞춤(목표 12%)"]
yt = H.yearly({k: rets[k] for k in yk})
yt.to_csv(os.path.join(H.RES, "3_최종_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별]\n" + H.md_table(yt, pct_cols="all"))
fr = rets["(나) 모델 없는 최종: 20일 변동성 낮을 때만"]
P("\n[데이터 검사] (나) 일간 상위 5일: " + ", ".join(f"{x.date()} {v * 100:+.2f}%" for x, v in fr.nlargest(5).items()))
P("[데이터 검사] (나) 일간 하위 5일: " + ", ".join(f"{x.date()} {v * 100:+.2f}%" for x, v in fr.nsmallest(5).items()))
P(f"[데이터 검사] (나) 변동성 / SPY = {fr.std() / rets['SPY 보유'].std():.2f}배")

# 차트
from matplotlib.ticker import FuncFormatter, NullFormatter


def cum(fname, keys, title, R=rets):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for k in keys:
        ax.plot((1 + R[k]).cumprod(), label=k, linewidth=2.0 if "최종" in k else 1.1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}배"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(H.CH, fname), dpi=130)
    plt.close(fig)


cum("1_누적수익_최종.png", ["SPY 보유", "200일선 위에서만", "(가) CNN 최종: 200일선 + CNN 위험 낮을 때만", "(나) 모델 없는 최종: 20일 변동성 낮을 때만", "변동성 맞춤(목표 12%)"],
    "SPY 시장 타이밍 누적(로그, 다음 날 체결): CNN 위험 신호 vs 모델 없는 변동성")
cum("5_표본밖기간_1994_2011.png", [k for k in rets if k.startswith("1994~2011")], "표본 밖 기간 SPY 1994~2011: 모델 없는 규칙")
# AUC 막대
cls1 = pd.read_csv(os.path.join(H.RES, "1_rev1_분류.csv"), index_col=0)
keys = ["CNN 전체 시드42", "CNN 전체 시드43", "CNN 전체 시드44", "CNN 전체 시드45", "CNN 전체 시드46", "CNN 전체(시드5 평균)", "CNN 고른 자산(시드5 평균)", "로지스틱(그림)", "EWMA 변동성(λ0.94)", "SPY 20일 변동성", "SPY 5일 변동성", "VIX"]
fig, ax = plt.subplots(figsize=(10, 4.2))
vals = [cls1.loc[k, "AUC"] for k in keys]
ax.barh(range(len(keys)), vals, color=["tab:gray"] * 7 + ["tab:blue"] * 5)
ax.set_yticks(range(len(keys)))
ax.set_yticklabels(keys, fontsize=8)
ax.axvline(0.5, color="k", lw=0.8, ls="--")
for i, v in enumerate(vals):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0.45, 0.78)
ax.set_title("5일 안 −3% 급락 예측 AUC (표본 밖 2012~): 그림 모델 vs 단순 변동성·VIX".replace("−", "-"))
fig.tight_layout()
fig.savefig(os.path.join(H.CH, "2_급락AUC_비교.png"), dpi=130)
plt.close(fig)
# 변동성 구간별 AUC
at = pd.read_csv(os.path.join(H.RES, "2_rev2_A_구간별AUC.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(8, 3.8))
at[["CNN AUC", "20일 변동성 AUC", "VIX AUC"]].plot.bar(ax=ax, rot=0)
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_title("같은 변동성 구간 안 급락 AUC: CNN은 정보 없음")
ax.set_ylim(0.3, 0.75)
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(H.CH, "3_변동성구간별_AUC.png"), dpi=130)
plt.close(fig)
# 낙폭
fig, ax = plt.subplots(figsize=(11, 3.6))
for k in ["SPY 보유", "200일선 위에서만", "(가) CNN 최종: 200일선 + CNN 위험 낮을 때만", "(나) 모델 없는 최종: 20일 변동성 낮을 때만"]:
    c = (1 + rets[k]).cumprod()
    ax.plot(c / c.cummax() - 1, label=k, linewidth=1.4 if "최종" in k else 0.9)
ax.set_title("낙폭")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(H.CH, "4_낙폭.png"), dpi=130)
plt.close(fig)
P("\n[차트] charts/1_누적수익_최종.png, 2_급락AUC_비교.png, 3_변동성구간별_AUC.png, 4_낙폭.png, 5_표본밖기간_1994_2011.png")
with open(os.path.join(H.RES, "3_rev3_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료]")
