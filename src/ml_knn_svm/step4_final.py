# -*- coding: utf-8 -*-
"""4회차(보완 3, 최종): 보완 2 결과를 보고 떠오른 보완점 전부(버퍼 0.3)
후보: 한국 = knn_mkt3(시장 특징 배율 3, k 1,000), 미국 = regime40_nd(국면 유사도 이웃 40, 상태 3개)
비교: regime20(기본 국면 유사도), 1-4 후보(시장 특징 LightGBM), 저변동 규칙, 유니버스 동일가중
① 국면 유사도 이웃 주변값(상태 3개) k 30·50·60 — 미국 regime40_nd 가 우연히 고른 값인지
② 선형 국면 규칙(regime_lin): 매달 과거 날짜의 특징별 상관을 시장 상태 3개에 선형 회귀 → 오늘 상태로 가중치 예측.
   이웃 대신 직선 하나 — 해석 가능하고 BRAIN 수식으로 옮기기 쉬운 형태가 성과를 얼마나 남기는지
③ 상위 5%·20%
④ 무작위 대조 200번(같은 월말 표본·같은 버퍼)
⑤ 소수 쏠림: 보유 종목·월 수익 상위 1%·5% 제거
⑥ 손익분기 편도 비용(비용 0·1·2·3·4·6배)
⑦ 선택 편향: 1~3회차 모든 변형 중 앞 절반 t 로만 골랐다면 뒤 절반 t, 본페로니 기준
⑧ 특정 해 제외: 2008~2009·2020·2025
⑨ 생존편향 점검: 고른 종목 중 나중 상장폐지 비율
⑩ 요인 회귀(시장·규모·가치·모멘텀 등, cv_bt.factors) + 국면별(지수 200일선 위/아래) 고른 종목 평균 특징 백분위
⑪ 연도별 수익·연도별 IC, 차트 6장
출력: results/4_*.csv, charts/*.png, work/log4.txt
"""
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import ks_lib as K

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
T, M, E, CB, L = K.T, K.M, K.E, K.CB, K.L
p = K.p
t0 = time.time()
BUF = 0.3
ST3 = ("mkt_tr", "mkt_v60", "mkt_r21")
OUT = {k: [] for k in ["main", "param", "q", "rnd", "conc", "be", "sel", "excl", "delist", "freg", "tilt", "yr", "icy"]}
CUR = {}
CAND = {"KR": "knn_mkt3", "US": "regime40_nd"}


def hb(stage):
    subprocess.run([sys.executable, str(K.WORK / "heartbeat.py"), stage], capture_output=True)


def line(name, tag, met):
    return (f"{name} {tag:24s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
            f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} "
            f"뒤t {met['뒤 동일가중 대비 t']:.2f} 회전 {met['연 회전율(편도)']:.1f} 거래 {met['거래 수']:.0f} "
            f"롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) IC {met['월 IC']:.3f}")


def regime_lin(df, dtab, feats, cidx, state=ST3, start="2005-01-01", min_hist=150):
    """매달 d0: 후보 날짜(레이블이 d0 − 5거래일 전에 끝남)의 특징별 상관 IC_f 를 표준화한 상태에 선형 회귀
    IC_f = a_f + Σ b_fs z_s → 오늘 상태 z0 로 w_f 예측 → 점수 = Σ w_f (특징 순위 − 0.5). 반환 (예측, 가중치, 계수)"""
    S = dtab[list(state)]
    ICm = dtab[[f"ic_{f}" for f in feats]].values
    dates = dtab.index
    t1v = dtab["t1max"].values
    ism = df["is_m"].values
    mdates = pd.DatetimeIndex(np.unique(df.loc[ism, "d"].values))
    mdates = mdates[mdates >= start]
    W, B = {}, {}
    for d0 in mdates:
        kk = cidx.searchsorted(d0)
        cut = cidx[max(kk - 5, 0)]
        cand = np.where((t1v < np.datetime64(cut)) & (dates.values < np.datetime64(d0)))[0]
        cand = cand[np.isfinite(S.values[cand]).all(axis=1) & np.isfinite(ICm[cand]).all(axis=1)]
        if len(cand) < min_hist or not np.isfinite(S.loc[d0].values).all():
            continue
        Sc = S.values[cand]
        mu, sd = Sc.mean(axis=0), Sc.std(axis=0)
        X = np.column_stack([np.ones(len(cand)), (Sc - mu) / sd])
        beta, *_ = np.linalg.lstsq(X, ICm[cand], rcond=None)
        x0 = np.concatenate([[1.0], (S.loc[d0].values - mu) / sd])
        W[d0] = x0 @ beta
        B[d0] = beta
    Wd = pd.DataFrame.from_dict(W, orient="index", columns=feats)
    mm = df[ism & df["d"].isin(Wd.index).values]
    Xf = mm[feats].fillna(0.5).values - 0.5
    pred = np.full(len(df), np.nan)
    pred[np.where(ism & df["d"].isin(Wd.index).values)[0]] = (Xf * Wd.reindex(mm["d"]).values).sum(axis=1)
    return K._out(df, pred), Wd, B


# ⑦ 선택 편향(파일만 읽음)
allv = []
for f, pre in [("1_전략.csv", "1회차 "), ("2_전략.csv", "2회차 "), ("3_전략.csv", "3회차 ")]:
    x = pd.read_csv(K.OUT / f)
    x = x[~x["설정"].astype(str).str.contains("동일가중|random|위약|shuf|lgb|LightGBM|1-4|저변동")].copy()
    x["설정"] = pre + x["설정"].astype(str)
    allv.append(x)
allv = pd.concat(allv, ignore_index=True)
for name in ["KR", "US"]:
    a = allv[allv["시장"] == name].drop_duplicates("설정")
    best = a.sort_values("앞 동일가중 대비 t", ascending=False).iloc[0]
    OUT["sel"].append({"시장": name, "변형 수": len(a), "앞 절반으로 고른 설정": best["설정"], "앞 t": best["앞 동일가중 대비 t"],
                       "뒤 t": best["뒤 동일가중 대비 t"], "뒤 연수익": best["뒤 연수익"],
                       "뒤 t 중앙값(모든 변형)": a["뒤 동일가중 대비 t"].median(),
                       "전체 t 최댓값": a["동일가중 대비 t"].max(),
                       "본페로니 기준 t(양측 5%)": norm.ppf(1 - 0.025 / len(a))})
    r = OUT["sel"][-1]
    p(f"[{name}] 선택 편향: 변형 {r['변형 수']}개, 앞 절반으로 고름 {r['앞 절반으로 고른 설정']} 앞 t {r['앞 t']:.2f} → 뒤 t {r['뒤 t']:.2f}"
      f"(뒤 연 {r['뒤 연수익']:.1%}), 뒤 t 중앙값 {r['뒤 t 중앙값(모든 변형)']:.2f}, 본페로니 기준 {r['본페로니 기준 t(양측 5%)']:.2f}")

for name in ["KR", "US"]:
    mk = M.market(name)
    cidx = mk["C"].index
    df = K.frame(mk)
    fa = T.feats_for(name)
    dtab = K.date_table(mk, df, fa)
    end = mk["U"].index[-1]
    Rr = mk["R"].astype("float64").fillna(0.0)
    pr = {}
    pr["knn_mkt3"] = pd.read_pickle(K.WORK / f"p2_{name}_knn_mkt3.pkl")
    pr["regime20"], W20 = K.regime_knn(df, dtab, fa, cidx, k=20)
    pr["regime40_nd"], W40 = K.regime_knn(df, dtab, fa, cidx, k=40, state=ST3)
    pr["regime_lin"], Wlin, Blin = regime_lin(df, dtab, fa, cidx)
    pr["1-4 후보(시장 특징 LightGBM)"] = K.lgb_pred(name, K.LGB_MKT[name])
    pr["저변동 규칙"] = K.lowvol_pred(df)
    cand = pr[CAND[name]]
    mm0 = CB.month_points(pr["knn_mkt3"])
    ew = CB.ew_ret(mk, mm0["d"].min())
    f, fcols = CB.factors(mk)
    RES = {}
    WH = {}
    for tag, x in pr.items():
        met, res, W, WS = T.strat(mk, x, ew, tag, buffer=BUF)
        met2, _, _, _ = T.strat(mk, x, ew, tag, buffer=BUF, cost_mult=2.0)
        met["비용 2배 연"] = met2["연수익(CAGR)"]
        met["후보"] = tag == CAND[name]
        OUT["main"].append(met)
        RES[tag] = res["ret"]
        WH[tag] = W
        p(line(name, tag, met) + f" 비용2배 {met['비용 2배 연']:.1%}")
        fr = CB.freg(res["ret"], f, fcols)
        OUT["freg"].append(dict(fr, 시장=name, 설정=tag))
        p(f"   요인 회귀 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R2 {fr['R2']:.2f} " +
          " ".join(f"{c} {fr[c]:+.2f}({fr[c + '_t']:.1f})" for c in fcols))
    # 선형 규칙 계수(마지막 달) 기록
    lastb = Blin[max(Blin)]
    p(f"{name} 선형 국면 규칙 계수(마지막 달, 행 = 절편·200일선 거리·60일 변동성·21일 수익)\n" +
      pd.DataFrame(lastb, index=["절편"] + list(ST3), columns=fa).round(3).to_string())
    pd.DataFrame(lastb, index=["절편"] + list(ST3), columns=fa).to_csv(K.OUT / f"4_선형국면규칙_계수_{name}.csv", encoding="utf-8-sig")
    hb(f"보완 3 계산 중 {name} 주요 설정 끝")
    # ① 이웃 주변값
    for k in (30, 50, 60):
        x, _ = K.regime_knn(df, dtab, fa, cidx, k=k, state=ST3)
        met, _, _, _ = T.strat(mk, x, ew, f"regime{k}_nd", buffer=BUF)
        OUT["param"].append(met)
        p(line(name, f"주변값 regime{k}_nd", met))
    # ③ 상위 5%·20%
    for q in (0.05, 0.2):
        met, _, _, _ = T.strat(mk, cand, ew, f"후보 상위 {q:.0%}", q=q, buffer=max(BUF, q * 3))
        OUT["q"].append(met)
        p(line(name, f"상위 {q:.0%}", met))
    # ⑥ 손익분기 비용
    for cm in (0, 1, 2, 3, 4, 6):
        met, _, _, _ = T.strat(mk, cand, ew, f"비용 {cm}배", buffer=BUF, cost_mult=cm)
        OUT["be"].append({"시장": name, "비용배수": cm, "편도 비용": mk["cost"] * cm, "연수익": met["연수익(CAGR)"],
                          "동일가중 대비 알파": met["동일가중 대비 알파"], "t": met["동일가중 대비 t"]})
    be = pd.DataFrame([r for r in OUT["be"] if r["시장"] == name])
    a = be["동일가중 대비 알파"].values
    xx = be["편도 비용"].values
    bep = np.interp(0, a[::-1], xx[::-1]) if (a <= 0).any() else np.nan
    p(f"{name} 손익분기 편도 비용 ≈ {bep:.2%} (현재 {mk['cost']:.2%}), 비용별 알파 " +
      " ".join(f"{r['편도 비용']:.2%}:{r['동일가중 대비 알파']:+.1%}" for _, r in be.iterrows()))
    OUT["be"].append({"시장": name, "비용배수": "손익분기", "편도 비용": bep})
    # ④ 무작위 대조 200번
    met_c = [m for m in OUT["main"] if m.get("후보") and m.get("설정") == CAND[name]][-1]
    mm = CB.month_points(cand)
    rng = np.random.default_rng(0)
    cg, sh = [], []
    for k_ in range(200):
        mr = mm[["d", "code"]].copy()
        mr["rs"] = rng.random(len(mr))
        Wr, _ = CB.weights_from(mr, score="rs", buffer=BUF)
        rr = E.backtest(Rr, mk["rf"], Wr, cost=mk["cost"], end=end)["ret"]
        mt = E.metrics(rr, mk["rf"])
        cg.append(mt["연수익(CAGR)"])
        sh.append(mt["샤프"])
        if k_ % 50 == 49:
            hb(f"보완 3 계산 중 {name} 무작위 {k_ + 1}/200")
    cg, sh = np.array(cg), np.array(sh)
    OUT["rnd"].append({"시장": name, "후보": CAND[name], "후보 연수익": met_c["연수익(CAGR)"], "무작위 연수익 중앙값": np.median(cg),
                       "무작위 95% 분위": np.quantile(cg, 0.95), "무작위 최댓값": cg.max(),
                       "후보 백분위(연수익)": (cg < met_c["연수익(CAGR)"]).mean(), "후보 샤프": met_c["샤프"],
                       "무작위 샤프 중앙값": np.median(sh), "후보 백분위(샤프)": (sh < met_c["샤프"]).mean()})
    r = OUT["rnd"][-1]
    p(f"{name} 무작위 200번: 연수익 중앙값 {r['무작위 연수익 중앙값']:.1%} 95% {r['무작위 95% 분위']:.1%} 최대 {r['무작위 최댓값']:.1%} → 후보 {r['후보 연수익']:.1%} "
      f"백분위 {r['후보 백분위(연수익)']:.1%}, 샤프 중앙값 {r['무작위 샤프 중앙값']:.2f} → 후보 {r['후보 샤프']:.2f}")
    CUR.setdefault(name, {})["무작위"] = cg
    # ⑤ 소수 쏠림(월말 표본 21일 수익 근사, 비용 전)
    Wc = WH[CAND[name]]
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
    # ⑧ 특정 해 제외
    rc = RES[CAND[name]]
    for lab, yrs in [("전체", []), ("2008~2009 제외", [2008, 2009]), ("2020 제외", [2020]), ("2025 제외", [2025]), ("2025~2026 제외", [2025, 2026])]:
        m_ = ~rc.index.year.isin(yrs)
        a_, t_ = L.alpha_vs(rc[m_], ew.reindex(rc.index).fillna(0)[m_], mk["rf"])
        OUT["excl"].append({"시장": name, "구간": lab, "동일가중 대비 알파": a_, "t": t_})
        p(f"{name} {lab}: 동일가중 대비 {a_:+.1%}(t {t_:.2f})")
    # ⑨ 생존편향 점검
    lastp = mk["C"].apply(lambda s: s.last_valid_index())
    dl = lastp < (end - pd.Timedelta(days=60))
    hold["상폐"] = hold["code"].map(dl).fillna(False).astype(bool)
    hh = hold.dropna(subset=["ret"])
    OUT["delist"].append({"시장": name, "보유 종목·월 수": len(hh), "나중 상장폐지 비율": hh["상폐"].mean(),
                          "그 종목 다음 21일 평균": hh.loc[hh["상폐"], "ret"].mean(), "나머지 평균": hh.loc[~hh["상폐"], "ret"].mean(),
                          "유니버스 안 나중 상장폐지 비율": mm["code"].map(dl).fillna(False).astype(bool).mean()})
    r = OUT["delist"][-1]
    p(f"{name} 생존편향 점검: 보유 중 나중 상장폐지 {r['나중 상장폐지 비율']:.1%}(유니버스 {r['유니버스 안 나중 상장폐지 비율']:.1%}), "
      f"그 종목 다음 21일 {r['그 종목 다음 21일 평균']:+.2%} vs 나머지 {r['나머지 평균']:+.2%}")
    # ⑩ 국면별 고른 종목 특징
    feat_cols = ["beta", "ivol", "vol60", "mom12_1", "r21", "hi52", "liq20"] + (["mcap"] if name == "KR" else [])
    for tag in ["knn_mkt3", "regime20", "regime40_nd", "regime_lin", "1-4 후보(시장 특징 LightGBM)"]:
        rows = []
        for d, w in WH[tag].items():
            rows.append(pd.DataFrame({"d": d, "code": w.index}))
        hd = pd.concat(rows).merge(df[["d", "code"] + feat_cols + ["mkt_tr"]], on=["d", "code"], how="left")
        hd["국면"] = np.where(hd["mkt_tr"] > 0, "200일선 위", "200일선 아래")
        g = hd.groupby("국면")[feat_cols].mean()
        for reg_, rr_ in g.iterrows():
            OUT["tilt"].append(dict(rr_.to_dict(), 시장=name, 설정=tag, 국면=reg_))
    tl = pd.DataFrame([x for x in OUT["tilt"] if x["시장"] == name]).set_index(["설정", "국면"])[feat_cols]
    p(f"{name} 국면별 보유 종목 평균 특징 백분위(0.5 = 보통)\n" + tl.round(2).to_string())
    # ⑪ 연도별 수익·IC
    bench = mk["bench"].reindex(rc.index).fillna(0)
    ser = {"후보 " + CAND[name]: rc}
    for tag in ["knn_mkt3", "regime20", "regime40_nd", "regime_lin", "1-4 후보(시장 특징 LightGBM)", "저변동 규칙"]:
        if tag != CAND[name]:
            ser[tag] = RES[tag]
    ser["유니버스 동일가중"] = ew.reindex(rc.index).fillna(0)
    ser[mk["bench_name"]] = bench
    for y in sorted(set(rc.index.year)):
        row = {"시장": name, "연도": y}
        for k_, s in ser.items():
            s = s[s.index.year == y]
            row[k_] = (1 + s).prod() - 1
        OUT["yr"].append(row)
    for tag in ["knn_mkt3", "regime20", "regime40_nd", "regime_lin"]:
        _, _, icc = T.month_ic(pr[tag])
        for y, v in icc.groupby(icc.index.year).mean().items():
            OUT["icy"].append({"시장": name, "설정": tag, "연도": y, "월 IC": v})
    CUR[name].update({"ser": ser, "W20": W20, "Wlin": Wlin})
    for k_, v in OUT.items():
        if v:
            pd.DataFrame(v).to_csv(K.OUT / f"4_{k_}.csv", index=False, encoding="utf-8-sig")
    hb(f"보완 3 계산 중 {name} 끝")
    p(f"{name} 끝 {time.time() - t0:.0f}초")

ren = {"main": "최종_전략", "param": "이웃주변값", "q": "분위", "rnd": "무작위대조", "conc": "소수쏠림", "be": "손익분기비용",
       "sel": "선택편향", "excl": "특정해제외", "delist": "생존편향점검", "freg": "요인회귀", "tilt": "국면별_보유특징",
       "yr": "최종_연도별", "icy": "연도별IC"}
for k_, v in OUT.items():
    pd.DataFrame(v).to_csv(K.OUT / f"4_{ren[k_]}.csv", index=False, encoding="utf-8-sig")
    (K.OUT / f"4_{k_}.csv").unlink(missing_ok=True)

# 차트
NM = {"KR": "한국", "US": "미국"}
for name in ["KR", "US"]:
    ser = CUR[name]["ser"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k_, s in ser.items():
        ax.plot((1 + s).cumprod(), label=k_, lw=2.2 if k_.startswith("후보") else 1.1)
    ax.set_yscale("log")
    ax.set_title(f"{NM[name]} — 누적 수익(로그, 비용 뒤, 상위 10%·버퍼 0.3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(K.CHART / f"1_누적수익_{name}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(CUR[name]["무작위"], bins=30, color="gray", alpha=0.7, label="무작위 순위 200번")
    r = [x for x in OUT["rnd"] if x["시장"] == name][0]
    ax.axvline(r["후보 연수익"], color="r", lw=2, label=f"후보 {r['후보 연수익']:.1%}")
    ax.set_title(f"{NM[name]} — 무작위 대조(같은 버퍼 규칙, 비용 뒤 연수익)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(K.CHART / f"3_무작위대조_{name}.png", dpi=130)
    plt.close(fig)
# 연도별 IC
icy = pd.DataFrame(OUT["icy"])
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for ax, (nm, g) in zip(axs, icy.groupby("시장")):
    g.pivot(index="연도", columns="설정", values="월 IC").plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{NM[nm]} — 연도별 월 IC(예측 vs 다음 21일 수익 순위 상관)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(K.CHART / "2_연도별IC.png", dpi=130)
plt.close(fig)
# 국면 가중치 시계열(한국 regime20)
W20 = CUR["KR"]["W20"]
fig, ax = plt.subplots(figsize=(11, 4.8))
for c, lb in [("hi52", "52주 고점 근접"), ("beta", "베타"), ("mom12_1", "12-1 모멘텀"), ("ivol", "잔차 변동성"), ("r21", "21일 수익")]:
    ax.plot(W20.index, W20[c].rolling(3, min_periods=1).mean(), label=lb, lw=1.2)
ax.axhline(0, color="k", lw=0.8)
ax.set_title("한국 — 비슷한 과거 국면 20개에서 가져온 특징 가중치(3개월 평균)")
ax.legend(fontsize=8, ncol=5)
fig.tight_layout()
fig.savefig(K.CHART / "4_국면가중치_KR.png", dpi=130)
plt.close(fig)
# 위약 비교 막대
s2 = pd.read_csv(K.OUT / "3_전략.csv")
labs = [("knn_mkt3 +버퍼", "KNN 시장특징 배율3"), ("knn_mkt3_shuf +버퍼", "  └ 위약(날짜 섞기)"),
        ("regime20 +버퍼", "국면 유사도 20"), ("regime20_shuf0 +버퍼", "  └ 위약 시드0"), ("regime20_shuf1 +버퍼", "  └ 위약 시드1"),
        ("regime20_shuf2 +버퍼", "  └ 위약 시드2"), ("regime20_lag4 +버퍼", "  └ 상태 4주 늦춤")]
fig, ax = plt.subplots(figsize=(10, 4.8))
xs = np.arange(len(labs))
for i, nm in enumerate(["KR", "US"]):
    g = s2[s2["시장"] == nm].set_index("설정")
    ax.bar(xs + (i - 0.5) * 0.38, [g.loc[a_, "동일가중 대비 t"] for a_, _ in labs], width=0.38, label=NM[nm])
ax.set_xticks(xs)
ax.set_xticklabels([b for _, b in labs], rotation=20, ha="right", fontsize=8)
ax.axhline(2, color="r", lw=0.8, ls="--")
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("동일가중 대비 알파 t")
ax.set_title("실제 시장 상태 vs 섞은·늦춘 상태(위약)")
ax.legend()
fig.tight_layout()
fig.savefig(K.CHART / "5_위약비교.png", dpi=130)
plt.close(fig)
be = pd.DataFrame([r for r in OUT["be"] if r["비용배수"] != "손익분기"])
fig, ax = plt.subplots(figsize=(8, 4.5))
for nm, g in be.groupby("시장"):
    ax.plot(g["편도 비용"].astype(float) * 100, g["동일가중 대비 알파"].astype(float) * 100, marker="o", label=f"{NM[nm]} {CAND[nm]}")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("편도 비용(%)")
ax.set_ylabel("동일가중 대비 알파(연 %)")
ax.set_title("거래비용에 따른 알파(후보, 버퍼 0.3)")
ax.legend()
fig.tight_layout()
fig.savefig(K.CHART / "6_비용민감도.png", dpi=130)
plt.close(fig)
p(f"끝 {time.time() - t0:.0f}초")
