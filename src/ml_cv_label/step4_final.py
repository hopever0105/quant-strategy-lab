# -*- coding: utf-8 -*-
"""최종 실행 (결과기록 ⑤ '보완 3' ①~⑥)
① 선택 편향: 2·3회차 변형(2005~ 시작, 비용 1배)을 앞 절반 동일가중 대비 t 로만 골랐다면 → 그 설정의 뒤 절반
② 무작위 대조: 같은 월말 표본에서 무작위 순위 + 같은 버퍼 규칙 200번 → 후보 연수익·샤프 백분위
③ 소수 쏠림: 보유 종목·월 수익 상위 5% 제거 뒤 상위 − 동일가중(비용 전, 단순 동일가중 월 근사)
④ 손익분기 편도 비용
⑤ 미국: 후보 vs 60일 변동성 낮은 10% 규칙(버퍼 있음·없음) 월 차이 t
⑥ 차트 5장 + 최종 연도별
출력: results/4_*.csv, charts/*.png, work/log4.txt
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cv_bt as C
import ml_cv as M

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
E = M.E
t0 = time.time()
SEL, RND, CONC, BE, US5 = [], [], [], [], []


def p(s):
    print(s, flush=True)


def cand_points(name):
    preds = [pd.read_pickle(M.WORK / f"pred2_{name}_tb_w.pkl")] + [pd.read_pickle(M.WORK / f"pred3_{name}_tbw_s{s}.pkl") for s in (1, 2)]
    avg = preds[0][["d", "code"] + M.FEATS].copy()
    avg["p"] = np.mean([d["p"].values for d in preds], axis=0)
    return C.month_points(avg)


# ① 선택 편향
v2 = pd.read_csv(M.OUT / "2_변형.csv")
v2 = v2[v2["비용배수"] == 1.0]
v3 = pd.read_csv(M.OUT / "3_후보와변형.csv")
allv = pd.concat([v2, v3], ignore_index=True)
allv = allv[~allv["설정"].str.contains("2009")]
allv["시작"] = allv["시작"].astype(str)
for name in ["KR", "US"]:
    a = allv[allv["시장"] == name].drop_duplicates("설정")
    best = a.sort_values("앞 동일가중 대비 t", ascending=False).iloc[0]
    full = a.sort_values("동일가중 대비 t", ascending=False).iloc[0]
    SEL.append({"시장": name, "변형 수": len(a), "앞 절반으로 고른 설정": best["설정"], "그 설정 앞 t": best["앞 동일가중 대비 t"],
                "그 설정 뒤 t": best["뒤 동일가중 대비 t"], "그 설정 뒤 연수익": best["뒤 연수익"],
                "전체로 고른 설정": full["설정"], "전체 t": full["동일가중 대비 t"],
                "뒤 t 중앙값(모든 변형)": a["뒤 동일가중 대비 t"].median(), "본페로니 기준 t(양측 5%, 변형 수)": float(
                    __import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - 0.025 / len(a)))})
    r = SEL[-1]
    p(f"[{name}] 변형 {r['변형 수']}개. 앞 절반으로 고름: {r['앞 절반으로 고른 설정']} (앞 t {r['그 설정 앞 t']:.2f} → 뒤 t {r['그 설정 뒤 t']:.2f}, 뒤 연 {r['그 설정 뒤 연수익']:.1%}) "
      f"| 전체로 고름: {r['전체로 고른 설정']} (t {r['전체 t']:.2f}) | 뒤 t 중앙값 {r['뒤 t 중앙값(모든 변형)']:.2f} | 보정 기준 t {r['본페로니 기준 t(양측 5%, 변형 수)']:.2f}")

curves = {}
for name in ["KR", "US"]:
    mk = M.market(name)
    mm = cand_points(name)
    ew = C.ew_ret(mk, mm["d"].min())
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = mk["U"].index[-1]
    W, WS = C.weights_from(mm, buffer=0.3)
    res = E.backtest(Rr, mk["rf"], W, cost=mk["cost"], end=end)
    met = E.metrics(res["ret"], mk["rf"])
    curves[name] = {"후보": res["ret"], "동일가중": ew, mk["bench_name"]: mk["bench"].reindex(res["ret"].index).fillna(0)}
    # ② 무작위 대조
    rng = np.random.default_rng(0)
    cg, sh = [], []
    for k in range(200):
        mr = mm[["d", "code"]].copy()
        mr["rs"] = rng.random(len(mr))
        Wr, _ = C.weights_from(mr, score="rs", buffer=0.3)
        rr = E.backtest(Rr, mk["rf"], Wr, cost=mk["cost"], end=end)["ret"]
        m_ = E.metrics(rr, mk["rf"])
        cg.append(m_["연수익(CAGR)"])
        sh.append(m_["샤프"])
    cg, sh = np.array(cg), np.array(sh)
    RND.append({"시장": name, "후보 연수익": met["연수익(CAGR)"], "무작위 연수익 중앙값": np.median(cg), "무작위 5~95%": f"{np.percentile(cg, 5):.1%}~{np.percentile(cg, 95):.1%}",
                "후보 연수익 백분위": (cg < met["연수익(CAGR)"]).mean() * 100, "후보 샤프": met["샤프"], "무작위 샤프 중앙값": np.median(sh),
                "후보 샤프 백분위": (sh < met["샤프"]).mean() * 100})
    r = RND[-1]
    p(f"[{name}] 무작위 200번: 연 {r['무작위 연수익 중앙값']:.1%}({r['무작위 5~95%']}) vs 후보 {r['후보 연수익']:.1%} → 백분위 {r['후보 연수익 백분위']:.0f}, "
      f"샤프 {r['무작위 샤프 중앙값']:.2f} vs {r['후보 샤프']:.2f} → {r['후보 샤프 백분위']:.0f}  ({time.time() - t0:.0f}초)")
    # ③ 소수 쏠림 (월말 보유 → 다음 리밸런싱일까지 단순 수익, 동일가중)
    CF = mk["C"].ffill().astype("float64")
    rb = sorted(W)
    rows = []
    for a, b in zip(rb[:-1], rb[1:]):
        rr = CF.loc[b] / CF.loc[a] - 1
        u = mm[mm["d"] == a]["code"].values
        rows.append({"d": a, "top": rr.reindex(W[a].index).values, "ew": np.nanmean(rr.reindex(u).values)})
    allr = np.concatenate([x["top"] for x in rows])
    thr = np.nanpercentile(allr, 95)
    ex_all = np.array([np.nanmean(x["top"]) - x["ew"] for x in rows])
    ex_cut = np.array([np.nanmean(np.where(x["top"] >= thr, np.nan, x["top"])) - x["ew"] for x in rows])
    m1, t1 = E.nw_t(pd.Series(ex_all))
    m2, t2 = E.nw_t(pd.Series(ex_cut))
    # 동일가중도 같은 방식으로 상위 5% 를 빼야 공정 → 유니버스 상위 5% 제거 동일가중과 비교
    ex_cut2 = []
    for x, (a, b) in zip(rows, zip(rb[:-1], rb[1:])):
        rr = (CF.loc[b] / CF.loc[a] - 1).reindex(mm[mm["d"] == a]["code"].values).values
        ex_cut2.append(np.nanmean(np.where(x["top"] >= thr, np.nan, x["top"])) - np.nanmean(np.where(rr >= thr, np.nan, rr)))
    m3, t3 = E.nw_t(pd.Series(ex_cut2))
    CONC.append({"시장": name, "상위−동일가중 월(단순 근사, 비용 전)": m1, "t": t1, "보유 종목·월 상위 5% 제거 뒤": m2, "제거 뒤 t": t2,
                 "양쪽 다 같은 문턱 위 제거 뒤": m3, "양쪽 제거 t": t3, "문턱(월 수익)": thr})
    p(f"[{name}] 소수 쏠림: 상위−동일가중 월 {m1:+.2%}(t {t1:.2f}) → 보유 상위 5% 제거 {m2:+.2%}(t {t2:.2f}), 양쪽 같은 문턱 제거 {m3:+.2%}(t {t3:.2f}), 문턱 {thr:+.0%}")
    # ④ 손익분기 편도 비용
    g0 = E.backtest(Rr, mk["rf"], W, cost=0.0, end=end)
    ew0 = C.ew_ret(dict(mk, cost=0.0), mm["d"].min())
    yrs = len(g0["ret"]) / 252
    ex_ann = (E.to_month(g0["ret"]) - E.to_month(ew0.reindex(g0["ret"].index).fillna(0))).mean() * 12
    turn_ann = g0["turn"].sum() / yrs
    BE.append({"시장": name, "비용 전 상위−동일가중(연, 월평균×12)": ex_ann, "후보 연 회전율(편도)": turn_ann,
               "손익분기 편도 비용(동일가중 비용 무시)": ex_ann / (2 * turn_ann), "가정 편도": mk["cost"]})
    p(f"[{name}] 손익분기 편도 비용 {ex_ann / (2 * turn_ann):.2%} (가정 {mk['cost']:.2%}), 비용 전 초과 연 {ex_ann:+.1%}, 회전율 {turn_ann:.1f}")
    # ⑤ 저변동 규칙과 비교
    mm2 = mm.copy()
    mm2["lv"] = 1 - mm2["vol60"]
    for lab, buf in [("저변동 10%, 버퍼 없음", None), ("저변동 10% + 버퍼 30%", 0.3)]:
        Wl, _ = C.weights_from(mm2, score="lv", buffer=buf)
        rl = E.backtest(Rr, mk["rf"], Wl, cost=mk["cost"], end=end)["ret"]
        dm, dt = E.nw_t(E.to_month(res["ret"]) - E.to_month(rl.reindex(res["ret"].index).fillna(0)))
        ml = E.metrics(rl, mk["rf"])
        US5.append({"시장": name, "비교": lab, "저변동 연수익": ml["연수익(CAGR)"], "저변동 샤프": ml["샤프"], "후보 연수익": met["연수익(CAGR)"],
                    "후보 샤프": met["샤프"], "후보 − 저변동 월평균": dm, "t": dt})
        p(f"[{name}] 후보 vs {lab}: 저변동 연 {ml['연수익(CAGR)']:.1%}·샤프 {ml['샤프']:.2f}, 월 차이 {dm:+.2%}(t {dt:.2f})")
        if buf == 0.3:
            curves[name]["저변동 10% + 버퍼"] = rl

pd.DataFrame(SEL).to_csv(M.OUT / "4_선택편향.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(RND).to_csv(M.OUT / "4_무작위대조.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CONC).to_csv(M.OUT / "4_소수쏠림.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(BE).to_csv(M.OUT / "4_손익분기비용.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(US5).to_csv(M.OUT / "4_저변동비교.csv", index=False, encoding="utf-8-sig")
yr = pd.DataFrame({f"{n} {k}": (1 + v).groupby(v.index.year).prod() - 1 for n, d in curves.items() for k, v in d.items()})
yr.to_csv(M.OUT / "4_최종_연도별.csv", encoding="utf-8-sig")

# ⑥ 차트
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (n, d) in zip(axes, curves.items()):
    for k, v in d.items():
        ax.plot((1 + v).cumprod(), label=k, lw=1.6 if k == "후보" else 1.0)
    ax.set_yscale("log")
    ax.set_title(f"{'한국' if n == 'KR' else '미국'}: walk-forward 후보 누적(비용 후, 로그)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(M.CHART / "1_누적_후보.png", dpi=130)
plt.close(fig)

cv = pd.read_csv(M.OUT / "1_검증방법비교.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
order = ["섞은 K-fold", "섞지 않은 K-fold", "purged K-fold", "walk-forward(표본 밖)"]
for ax, n in zip(axes, ["KR", "US"]):
    s = cv[cv["시장"] == n]
    x = np.arange(5)
    for j, lab in enumerate(["고정 기간", "트리플 배리어"]):
        t = s[s["레이블"] == lab]
        vals = [t[t["검증"] == o]["AUC"].values[0] for o in order[:3]] + list(t[t["검증"] == order[3]]["AUC"].values)
        ax.bar(x + j * 0.38, vals, 0.38, label=lab)
    ax.set_xticks(x + 0.19)
    ax.set_xticklabels(["섞은\nK-fold", "섞지 않은\nK-fold", "purged\nK-fold", "표본 밖\n2005~12", "표본 밖\n2013~26"], fontsize=8)
    ax.set_ylim(0.49, 0.58)
    ax.axhline(0.5, color="k", lw=0.8)
    ax.set_title(f"{'한국' if n == 'KR' else '미국'}: 검증 방법별 AUC (주간 표본)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(M.CHART / "2_검증방법_AUC.png", dpi=130)
plt.close(fig)

syn = pd.read_csv(M.OUT / "0_가짜자료_누수시연.csv")
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(len(syn)), syn["AUC 평균"], color=["#c44", "#888", "#48c", "#4a4"])
ax.errorbar(range(len(syn)), syn["AUC 평균"], yerr=[syn["AUC 평균"] - syn["AUC 최소"], syn["AUC 최대"] - syn["AUC 평균"]], fmt="none", ecolor="k")
ax.set_xticks(range(len(syn)))
ax.set_xticklabels(["섞은\nK-fold", "섞지 않은\nK-fold", "purged\n+embargo", "walk-\nforward"])
ax.axhline(0.5, color="k", lw=0.8)
ax.set_ylim(0.45, 0.62)
ax.set_title("예측력 0 인 가짜 자료에서 검증 방법별 AUC")
fig.tight_layout()
fig.savefig(M.CHART / "3_가짜자료_누수.png", dpi=130)
plt.close(fig)

imp = pd.read_csv(M.OUT / "2_중요도_변동성상관.csv")
imp = imp[imp["항목"].str.startswith("특징 중요도")].copy()
imp["특징"] = imp["항목"].str.replace("특징 중요도(이득 비중) ", "", regex=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, n in zip(axes, ["KR", "US"]):
    pv = imp[imp["시장"] == n].pivot(index="특징", columns="설정", values="값").loc[M.FEATS]
    pv.plot.barh(ax=ax)
    ax.set_title(f"{'한국' if n == 'KR' else '미국'}: 특징 중요도(이득 비중, 2001~2024 학습)")
fig.tight_layout()
fig.savefig(M.CHART / "4_특징중요도.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(13, 4.5))
cols = [c for c in yr.columns if c.startswith("KR")]
yr[cols].plot.bar(ax=ax, width=0.8)
ax.set_title("한국: 연도별 수익(후보·동일가중·코스피·저변동)")
ax.axhline(0, color="k", lw=0.8)
fig.tight_layout()
fig.savefig(M.CHART / "5_한국_연도별.png", dpi=130)
plt.close(fig)
p(f"끝 {time.time() - t0:.0f}초")
