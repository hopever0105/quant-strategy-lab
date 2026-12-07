# -*- coding: utf-8 -*-
"""4회차(보완 3, 최종): 후보 = 시장 특징 + 학습 회수 600, 시드 0~5 여섯 개 평균(mkt600 + mkt600_s345) + 버퍼 0.3, 한국·미국
① 파라미터 주변값: 시장 특징 모델에서 K=3·K=8, 은닉 64 (시드 0·1·2)
② 상위 5%·20%
③ 무작위 대조 200번(같은 월말 표본·같은 버퍼·같은 비용)
④ 소수 쏠림: 보유 종목·월 수익 상위 1%·5% 제거(월말 표본 21일 수익 근사, 비용 전)
⑤ 손익분기 비용: 비용 0·1·2·3·4·6배
⑥ 선택 편향: 1~3회차 모든 변형을 앞 절반 t 로만 골랐다면, 본페로니 기준
⑦ 특정 해 제외: 2009·2025·2008~2009·2020
⑧ 생존편향 점검: 보유 종목 중 나중에 상장폐지된 비율과 그 종목의 다음 21일 수익
⑨ 국면별 월 IC: 지수 200일선 위/아래, 지수 21일 수익 3분위 — 후보 vs 위약 vs 시장 특징 없음(ep600) → 시장 특징이 어디서 일하는지
⑩ 1-4 최종 후보(트리 + 시장 특징)와의 관계: 보유 겹침 비율, 월 초과수익 상관, 두 예측 순위 평균 결합
⑪ 선형 근사 규칙(BRAIN 수식 후보): 해마다 그 이전 해들의 후보 예측 순위를 특징 백분위로 선형 회귀(국면별 따로) → 다음 해 점수.
   미래정보 없이 '신경망이 한 일'을 선형 수식으로 얼마나 재현하는지
⑫ 최종 연도별 + 차트
출력: results/4_*.csv, charts/*.png, work/log4.txt
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import ca_lib as A

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
M, E, CB, L, T = A.M, A.E, A.CB, A.L, A.T
p = A.p
t0 = time.time()
BUF = 0.3
EP = dict(epochs=600, patience=30)
OUT = {k: [] for k in ["param", "q", "rnd", "conc", "be", "sel", "excl", "delist", "yr", "icreg", "tree", "lin", "coef"]}
CUR = {}


def line(name, tag, met):
    return (f"{name} {tag:24s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
            f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
            f"회전 {met['연 회전율(편도)']:.1f} 거래 {met['거래 수']:.0f} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) IC {met['월 IC']:.3f}")


def avg_p(a, b):
    x = a[["d", "code", "ret", "rk", "t1", "p"]].merge(b[["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"], how="inner")
    x["p"] = (x["p"] + x["q"]) / 2
    return x.drop(columns="q")


def rank_avg(a, b):
    x = a[["d", "code", "ret", "rk", "t1", "p"]].merge(b[["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"], how="inner")
    x["p"] = (x.groupby("d")["p"].rank(pct=True) + x.groupby("d")["q"].rank(pct=True)) / 2
    return x.drop(columns="q")


# ⑥ 선택 편향(파일만 읽음)
allv = []
for f, pre in [("1_전략.csv", "1회차 "), ("2_전략.csv", "2회차 "), ("3_전략.csv", "3회차 ")]:
    x = pd.read_csv(A.OUT / f)
    x = x[~x["설정"].isin(["유니버스 동일가중", "1-4 트리", "저변동 규칙", "1-4 트리 버퍼", "저변동 규칙 버퍼", "1-4 트리+시장 특징(시드 평균)",
                          "mkt600_placebo", "저변동 규칙 버퍼"])].copy()
    x["설정"] = pre + x["설정"].astype(str)
    allv.append(x)
allv = pd.concat(allv, ignore_index=True)
for name in ["KR", "US"]:
    a = allv[allv["시장"] == name].drop_duplicates("설정")
    best = a.sort_values("앞 동일가중 대비 t", ascending=False).iloc[0]
    OUT["sel"].append({"시장": name, "변형 수": len(a), "앞 절반으로 고른 설정": best["설정"], "앞 t": best["앞 동일가중 대비 t"],
                       "뒤 t": best["뒤 동일가중 대비 t"], "뒤 연수익": best["뒤 연수익"],
                       "뒤 t 중앙값(모든 변형)": a["뒤 동일가중 대비 t"].median(),
                       "본페로니 기준 t(양측 5%)": norm.ppf(1 - 0.025 / len(a))})
    r = OUT["sel"][-1]
    p(f"[{name}] 선택 편향: 변형 {r['변형 수']}개, 앞 절반으로 고름 {r['앞 절반으로 고른 설정']} 앞 t {r['앞 t']:.2f} → 뒤 t {r['뒤 t']:.2f}(뒤 연 {r['뒤 연수익']:.1%}), "
      f"뒤 t 중앙값 {r['뒤 t 중앙값(모든 변형)']:.2f}, 본페로니 기준 {r['본페로니 기준 t(양측 5%)']:.2f}")

for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    bf = T.base_frame(mk)
    tree0 = A.tree_pred(name, "reg_all")
    get = lambda tag, **kw: A.restrict(A.wf_ca(mk, feats, tag=tag, **kw)[0], tree0)   # noqa: E731
    cand = avg_p(get("mkt600", mkt=True, **EP), get("mkt600_s345", mkt=True, seeds=(3, 4, 5), **EP))
    nomkt = get("ep600", **EP)
    placebo = get("mkt600_placebo", mkt=True, mkt_shuffle=True, **EP)
    treem = A.restrict(A.tree_mkt_avg(name), cand)
    mm0 = CB.month_points(cand)
    ew = CB.ew_ret(mk, mm0["d"].min())
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = mk["U"].index[-1]
    met_c, res_c, Wc, WSc = T.strat(mk, cand, ew, "후보", buffer=BUF)
    p(line(name, "후보(시장 특징, 시드 6개)", met_c))
    met_n, res_n, Wn, _ = T.strat(mk, nomkt, ew, "시장 특징 없음", buffer=BUF)
    met_t, res_t, Wt, _ = T.strat(mk, treem, ew, "1-4 트리+시장 특징", buffer=BUF)

    # ① 파라미터 주변값
    for tag, kw in [("K3", dict(K=3)), ("K8", dict(K=8)), ("은닉 64", dict(hidden=(64,)))]:
        t1 = time.time()
        key = "mkt600_" + tag.replace(" ", "")
        pr = get(key, mkt=True, **EP, **kw)
        met, _, _, _ = T.strat(mk, pr, ew, tag, buffer=BUF)
        OUT["param"].append(met)
        p(line(name, "주변값 " + tag, met) + f"  ({time.time() - t1:.0f}초)")
    # ② 상위 5%·20%
    for q in (0.05, 0.2):
        met, _, _, _ = T.strat(mk, cand, ew, f"상위 {q:.0%}", q=q, buffer=max(BUF, q * 3))
        OUT["q"].append(met)
        p(line(name, f"상위 {q:.0%}", met))
    # ⑤ 손익분기 비용
    for cm in (0, 1, 2, 3, 4, 6):
        met, _, _, _ = T.strat(mk, cand, ew, f"비용 {cm}배", buffer=BUF, cost_mult=cm)
        OUT["be"].append({"시장": name, "비용배수": cm, "편도 비용": mk["cost"] * cm, "연수익": met["연수익(CAGR)"],
                          "동일가중 대비 알파": met["동일가중 대비 알파"], "t": met["동일가중 대비 t"]})
    be = pd.DataFrame([r for r in OUT["be"] if r["시장"] == name])
    a, x = be["동일가중 대비 알파"].values, be["편도 비용"].values
    if (a <= 0).any():
        bep = np.interp(0, a[::-1], x[::-1])
    else:
        sl = np.polyfit(x, a, 1)
        bep = -sl[1] / sl[0]
    p(f"{name} 손익분기 편도 비용 ≈ {bep:.2%} (현재 {mk['cost']:.2%}), 비용별 알파 " + " ".join(f"{r['편도 비용']:.2%}:{r['동일가중 대비 알파']:+.1%}" for _, r in be.iterrows()))
    OUT["be"].append({"시장": name, "비용배수": "손익분기(시험 범위 안 0 없으면 직선 외삽)", "편도 비용": bep})
    # ③ 무작위 대조
    mm = CB.month_points(cand)
    rng = np.random.default_rng(0)
    cg, sh = [], []
    for _ in range(200):
        mr = mm[["d", "code"]].copy()
        mr["rs"] = rng.random(len(mr))
        Wr, _ = CB.weights_from(mr, score="rs", buffer=BUF)
        rr = E.backtest(Rr, mk["rf"], Wr, cost=mk["cost"], end=end)["ret"]
        mt = E.metrics(rr, mk["rf"])
        cg.append(mt["연수익(CAGR)"])
        sh.append(mt["샤프"])
    cg, sh = np.array(cg), np.array(sh)
    OUT["rnd"].append({"시장": name, "후보 연수익": met_c["연수익(CAGR)"], "무작위 연수익 중앙값": np.median(cg), "무작위 95% 분위": np.quantile(cg, 0.95),
                       "후보 백분위(연수익)": (cg < met_c["연수익(CAGR)"]).mean(), "후보 샤프": met_c["샤프"], "무작위 샤프 중앙값": np.median(sh),
                       "후보 백분위(샤프)": (sh < met_c["샤프"]).mean()})
    r = OUT["rnd"][-1]
    p(f"{name} 무작위 대조 200번: 연수익 중앙값 {r['무작위 연수익 중앙값']:.1%} 95% {r['무작위 95% 분위']:.1%} → 후보 {r['후보 연수익']:.1%} 백분위 {r['후보 백분위(연수익)']:.1%}, "
      f"샤프 중앙값 {r['무작위 샤프 중앙값']:.2f} → 후보 {r['후보 샤프']:.2f} 백분위 {r['후보 백분위(샤프)']:.1%}")
    CUR.setdefault(name, {})["무작위"] = cg
    # ④ 소수 쏠림
    hold = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in Wc.items()])
    hold = hold.merge(mm[["d", "code", "ret"]], on=["d", "code"], how="left")
    allm = mm.groupby("d")["ret"].mean().rename("ewm")
    for cut in (0.0, 0.01, 0.05):
        h = hold.dropna(subset=["ret"])
        if cut:
            h = h[h["ret"] < h["ret"].quantile(1 - cut)]
        pm = h.groupby("d")["ret"].mean()
        ex = pm - allm.reindex(pm.index)
        OUT["conc"].append({"시장": name, "제거": f"상위 {cut:.0%}", "월 초과 평균": ex.mean(), "연 환산": ex.mean() * 12,
                            "t": ex.mean() / ex.std() * np.sqrt(len(ex))})
        p(f"{name} 소수 쏠림 상위 {cut:.0%} 제거: 월 초과 {ex.mean():+.2%}(연 {ex.mean() * 12:+.1%}, t {OUT['conc'][-1]['t']:.2f})")
    # ⑦ 특정 해 제외
    rc = res_c["ret"]
    for lab, yrs in [("전체", []), ("2009 제외", [2009]), ("2025 제외", [2025]), ("2008~2009 제외", [2008, 2009]), ("2020 제외", [2020])]:
        m_ = ~rc.index.year.isin(yrs)
        a_, t_ = L.alpha_vs(rc[m_], ew.reindex(rc.index).fillna(0)[m_], mk["rf"])
        OUT["excl"].append({"시장": name, "구간": lab, "동일가중 대비 알파": a_, "t": t_})
        p(f"{name} {lab}: 동일가중 대비 {a_:+.1%}(t {t_:.2f})")
    # ⑧ 생존편향 점검
    lastp = mk["C"].apply(lambda s: s.last_valid_index())
    dl = lastp < (end - pd.Timedelta(days=60))
    hold["상폐"] = hold["code"].map(dl).fillna(False).astype(bool)
    hh = hold.dropna(subset=["ret"])
    OUT["delist"].append({"시장": name, "보유 종목·월 수": len(hh), "나중 상장폐지 비율": hh["상폐"].mean(),
                          "그 종목 다음 21일 평균": hh.loc[hh["상폐"], "ret"].mean(), "나머지 평균": hh.loc[~hh["상폐"], "ret"].mean(),
                          "유니버스 안 나중 상장폐지 비율": mm["code"].map(dl).fillna(False).astype(bool).mean()})
    r = OUT["delist"][-1]
    p(f"{name} 생존편향 점검: 보유 중 나중 상장폐지 {r['나중 상장폐지 비율']:.1%}(유니버스 {r['유니버스 안 나중 상장폐지 비율']:.1%}), 그 종목 다음 21일 {r['그 종목 다음 21일 평균']:+.2%} vs 나머지 {r['나머지 평균']:+.2%}")
    # ⑨ 국면별 월 IC
    mkt_m = bf.groupby("d")[["mkt_tr", "mkt_r21"]].first()
    icd = {}
    for tag, pr in [("후보", cand), ("위약", placebo), ("시장 특징 없음", nomkt), ("1-4 트리+시장 특징", treem)]:
        _, _, ic = T.month_ic(pr)
        icd[tag] = ic
    icdf = pd.DataFrame(icd).join(mkt_m, how="left")
    icdf["200일선"] = np.where(icdf["mkt_tr"] < 0, "아래", "위")
    icdf["21일 수익 3분위"] = pd.qcut(icdf["mkt_r21"], 3, labels=["하위(급락 뒤)", "중간", "상위(급등 뒤)"])
    for col in ["200일선", "21일 수익 3분위"]:
        for k_, g in icdf.groupby(col, observed=True):
            row = {"시장": name, "구분": col, "국면": str(k_), "월 수": len(g)}
            for tag in icd:
                row[tag] = g[tag].mean()
                row[tag + " t"] = g[tag].mean() / g[tag].std() * np.sqrt(len(g))
            OUT["icreg"].append(row)
            p(f"{name} IC {col} {k_}({len(g)}개월): " + ", ".join(f"{t_} {row[t_]:.3f}(t {row[t_ + ' t']:.1f})" for t_ in icd))
    CUR[name]["icreg"] = pd.DataFrame([r for r in OUT["icreg"] if r["시장"] == name])
    # ⑩ 1-4 최종 후보와의 관계
    ov = []
    for d, w in Wc.items():
        if d in Wt:
            ov.append(len(set(w.index) & set(Wt[d].index)) / len(w))
    exc_c = E.to_month(res_c["ret"]) - E.to_month(ew.reindex(res_c["ret"].index).fillna(0))
    exc_t = E.to_month(res_t["ret"]) - E.to_month(ew.reindex(res_t["ret"].index).fillna(0))
    comb = rank_avg(cand, treem)
    met_cb, res_cb, _, _ = T.strat(mk, comb, ew, "오토인코더+트리(둘 다 시장 특징)", buffer=BUF)
    OUT["tree"].append({"시장": name, "보유 겹침 평균": np.mean(ov), "월 초과수익 상관": exc_c.corr(exc_t),
                        "후보 t": met_c["동일가중 대비 t"], "트리 t": met_t["동일가중 대비 t"], "결합 t": met_cb["동일가중 대비 t"],
                        "결합 연수익": met_cb["연수익(CAGR)"], "결합 앞 t": met_cb["앞 동일가중 대비 t"], "결합 뒤 t": met_cb["뒤 동일가중 대비 t"],
                        "결합 낙폭": met_cb["최대낙폭"], "결합 샤프": met_cb["샤프"]})
    p(f"{name} 1-4 트리+시장 특징과: 보유 겹침 {np.mean(ov):.0%}, 월 초과수익 상관 {exc_c.corr(exc_t):.2f}")
    p(line(name, "1-4 트리+시장 특징", met_t))
    p(line(name, "결합(순위 평균)", met_cb))
    # ⑪ 선형 근사 규칙(해마다 이전 해들로 적합)
    lf = cand[["d", "code", "ret", "rk", "t1", "p"]].merge(bf[["d", "code", "mkt_tr"] + feats], on=["d", "code"], how="left")
    lf["y"] = lf.groupby("d")["p"].rank(pct=True) - 0.5
    Xr = lf.groupby("d")[feats].rank(pct=True).fillna(0.5) - 0.5
    down = (lf["mkt_tr"] < 0).values
    yrs = lf["d"].dt.year.values
    sc = np.full(len(lf), np.nan)
    r2s = []
    for y in range(2006, 2027):
        for reg in (True, False):
            trm = (yrs < y) & (down == reg)
            tem = (yrs == y) & (down == reg)
            if trm.sum() < 1000 or tem.sum() == 0:
                continue
            b_ = np.linalg.lstsq(np.c_[np.ones(trm.sum()), Xr.values[trm]], lf["y"].values[trm], rcond=None)[0]
            sc[tem] = np.c_[np.ones(tem.sum()), Xr.values[tem]] @ b_
            pr_ = np.c_[np.ones(tem.sum()), Xr.values[tem]] @ b_
            yy = lf["y"].values[tem]
            r2s.append(1 - ((yy - pr_) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    lin = lf[["d", "code", "ret", "rk", "t1"]].copy()
    lin["p"] = sc
    met_l, res_l, _, _ = T.strat(mk, lin, ew, "선형 근사 규칙", buffer=BUF)
    met_l["후보 예측 순위 재현 R²(표본 밖 평균)"] = np.mean(r2s)
    OUT["lin"].append(met_l)
    p(line(name, "선형 근사 규칙", met_l) + f" 재현 R² {np.mean(r2s):.2f}")
    for reg, lab in [(True, "200일선 아래"), (False, "200일선 위")]:
        m_ = down == reg
        b_ = np.linalg.lstsq(np.c_[np.ones(m_.sum()), Xr.values[m_]], lf["y"].values[m_], rcond=None)[0]
        for f_, v in zip(["절편"] + feats, b_):
            OUT["coef"].append({"시장": name, "국면": lab, "특징": f_, "계수(전체 기간 적합, 설명용)": v})
        top = sorted(zip(feats, b_[1:]), key=lambda z: -abs(z[1]))[:6]
        p(f"{name} 선형 근사 계수({lab}, 전체 기간): " + ", ".join(f"{f_} {v:+.2f}" for f_, v in top))
    # ⑫ 연도별
    lv = cand[["d", "code", "ret", "rk", "t1"]].merge(bf[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = 1 - lv["vol60"]
    _, res_lv, _, _ = T.strat(mk, lv.drop(columns="vol60"), ew, "저변동", buffer=BUF)
    bench = mk["bench"].reindex(rc.index).fillna(0)
    ser = {"후보": rc, "시장 특징 없음": res_n["ret"], "1-4 트리+시장 특징": res_t["ret"], "선형 근사 규칙": res_l["ret"],
           "저변동 규칙": res_lv["ret"], "유니버스 동일가중": ew.reindex(rc.index).fillna(0), mk["bench_name"]: bench}
    for y in sorted(set(rc.index.year)):
        row = {"시장": name, "연도": y}
        for k_, s in ser.items():
            s = s[s.index.year == y]
            row[k_] = (1 + s).prod() - 1
        OUT["yr"].append(row)
    CUR[name]["ser"] = ser
    _, _, icc = T.month_ic(cand)
    _, _, icn = T.month_ic(nomkt)
    _, _, ict = T.month_ic(treem)
    CUR[name]["icy"] = pd.DataFrame({"후보": icc.groupby(icc.index.year).mean(), "시장 특징 없음": icn.groupby(icn.index.year).mean(),
                                     "1-4 트리+시장 특징": ict.groupby(ict.index.year).mean()})
    for k_, v in OUT.items():
        if v:
            pd.DataFrame(v).to_csv(A.OUT / f"4_{k_}.csv", index=False, encoding="utf-8-sig")

ren = {"param": "파라미터주변", "q": "분위", "rnd": "무작위대조", "conc": "소수쏠림", "be": "손익분기비용", "sel": "선택편향", "excl": "특정해제외",
       "delist": "생존편향점검", "yr": "최종_연도별", "icreg": "국면별IC", "tree": "트리와관계", "lin": "선형근사규칙", "coef": "선형근사계수"}
for k_, v in OUT.items():
    pd.DataFrame(v).to_csv(A.OUT / f"4_{ren[k_]}.csv", index=False, encoding="utf-8-sig")
    (A.OUT / f"4_{k_}.csv").unlink(missing_ok=True)

# 차트
KN = {"KR": "한국", "US": "미국"}
for name in ["KR", "US"]:
    ser = CUR[name]["ser"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k_, s in ser.items():
        ax.plot((1 + s).cumprod(), label=k_, lw=2.2 if k_ == "후보" else 1.1)
    ax.set_yscale("log")
    ax.set_title(f"{KN[name]} — 누적 수익(로그, 비용 뒤, 상위 10%·버퍼 0.3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(A.CHART / f"1_누적수익_{name}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    CUR[name]["icy"].plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{KN[name]} — 연도별 월 IC(예측 vs 다음 21일 수익 순위 상관)")
    fig.tight_layout()
    fig.savefig(A.CHART / f"2_연도별IC_{name}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(CUR[name]["무작위"], bins=30, color="gray", alpha=0.7, label="무작위 순위 200번")
    r = [x for x in OUT["rnd"] if x["시장"] == name][0]
    ax.axvline(r["후보 연수익"], color="r", lw=2, label=f"후보 {r['후보 연수익']:.1%}")
    ax.set_title(f"{KN[name]} — 무작위 대조(같은 버퍼 규칙·같은 비용)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(A.CHART / f"3_무작위대조_{name}.png", dpi=130)
    plt.close(fig)
    ir = CUR[name]["icreg"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tags = ["후보", "위약", "시장 특징 없음", "1-4 트리+시장 특징"]
    xs = np.arange(len(ir))
    for i, t_ in enumerate(tags):
        ax.bar(xs + (i - 1.5) * 0.2, ir[t_], width=0.2, label=t_)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a}\n{b}" for a, b in zip(ir["구분"], ir["국면"])], fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{KN[name]} — 국면별 월 IC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.CHART / f"4_국면별IC_{name}.png", dpi=130)
    plt.close(fig)
be = pd.DataFrame(OUT["be"])
be = be[be["비용배수"].apply(lambda v: not isinstance(v, str))]
fig, ax = plt.subplots(figsize=(8, 4.5))
for nm, g in be.groupby("시장"):
    ax.plot(g["편도 비용"].astype(float) * 100, g["동일가중 대비 알파"].astype(float) * 100, marker="o", label=KN[nm])
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("편도 비용(%)")
ax.set_ylabel("동일가중 대비 알파(연 %)")
ax.set_title("거래비용에 따른 알파(후보, 버퍼 0.3)")
ax.legend()
fig.tight_layout()
fig.savefig(A.CHART / "5_비용민감도.png", dpi=130)
plt.close(fig)
r2 = pd.concat([pd.read_csv(A.OUT / "1_R2.csv"), pd.read_csv(A.OUT / "3_R2.csv")])
r2 = r2[(r2["시드"] == "평균") & (r2["설정"].isin(["base", "mkt600"]))]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col in zip(axs, ["전체 R2", "예측 R2"]):
    for (nm, tg), g in r2.groupby(["시장", "설정"]):
        ax.plot(g["해"], g[col], marker="o", ms=3, label=f"{KN[nm]} {'기본' if tg == 'base' else '후보'}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("표본 밖 " + ("전체 R²(같은 달 요인 수익을 알 때)" if col == "전체 R2" else "예측 R²(학습 기간 평균 요인 수익)"))
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(A.CHART / "6_표본밖R2.png", dpi=130)
plt.close(fig)
p(f"끝 {time.time() - t0:.0f}초")
