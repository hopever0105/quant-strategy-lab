# -*- coding: utf-8 -*-
"""4회차(보완 3, 최종): 후보 = 시장 특징 넣은 순위 회귀 시드 3개 평균(reg_mkt_avg3) + 버퍼 0.3, 한국·미국
① 단순 국면 전환 규칙: 지수 200일선 아래 → 베타 높고·21일 수익 낮고·52주 고점에서 먼 종목, 위 → 12-1 모멘텀 높고·52주 고점 가깝고·베타 낮은 종목
   (트리가 찾은 것을 사람이 쓴 규칙으로 얼마나 재현하는지 + BRAIN 수식 후보)
② 파라미터 주변값: 잎 15·63, 나무 150·600(시드 0)
③ 상위 5%·20%
④ 무작위 대조: 같은 월말 표본·같은 버퍼 규칙, 무작위 순위 200번
⑤ 소수 쏠림: 보유 종목·월 수익 상위 5% 제거 뒤 상위 − 동일가중(비용 전, 월말 표본 21일 수익 근사)
⑥ 손익분기 비용: 비용 0·1·2·3·4·6배 → 동일가중 대비 알파가 0 이 되는 편도 비용
⑦ 선택 편향: 1~3회차 모든 변형을 앞 절반 t 로만 골랐다면 그 설정의 뒤 절반 t, 본페로니 기준
⑧ 특정 해 제외: 2009·2025·2008~2009 빼고 알파 t
⑨ 생존편향 점검: 고른 종목 중 나중에 상장폐지(데이터 끝 60일 전 마지막 가격)된 비율과 그 종목의 다음 달 수익
⑩ 차트 6장 + 최종 연도별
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

import tr_lib as T

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
M, E, CB, L = T.M, T.E, T.CB, T.L
t0 = time.time()
BUF = 0.3
OUT = {k: [] for k in ["rule", "param", "q", "rnd", "conc", "be", "sel", "excl", "delist", "yr"]}
CUR, ICY, IMPS = {}, {}, {}


def p(s):
    print(s, flush=True)


def get(name, tag, df, feats, kind, cidx, seed=0, prm=None):
    for fn in [T.WORK / f"pred4_{name}_{tag}.pkl", T.WORK / f"pred3_{name}_{tag}.pkl", T.WORK / f"pred2_{name}_{tag}.pkl"]:
        if fn.exists():
            return pd.read_pickle(fn)
    t1 = time.time()
    pr = T.wf(df, feats, kind, cidx, prm=dict({"random_state": seed}, **(prm or {})))
    pr.to_pickle(T.WORK / f"pred4_{name}_{tag}.pkl")
    p(f"{name} {tag} 학습·예측 {time.time() - t1:.0f}초")
    return pr


def rank_avg(ps):
    out = ps[0][["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = np.mean([x.groupby("d")["p"].rank(pct=True).values for x in ps], axis=0)
    return out


def line(name, tag, met):
    return (f"{name} {tag:22s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
            f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
            f"회전 {met['연 회전율(편도)']:.1f} 거래 {met['거래 수']:.0f} 롱숏월 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f})")


# ⑦ 선택 편향(파일만 읽음)
allv = []
for f, pre in [("1_전략.csv", "1회차 "), ("2_전략.csv", "2회차 "), ("3_전략.csv", "3회차(버퍼) ")]:
    x = pd.read_csv(T.OUT / f)
    x = x[x["설정"] != "유니버스 동일가중"].copy()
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
    cidx = mk["C"].index
    df = T.base_frame(mk)
    fa = T.feats_for(name)
    fm = T.feats_for(name, mkt=True)
    cand = rank_avg([get(name, "reg_mkt", df, fm, "reg", cidx)] + [get(name, f"reg_mkt_s{s}", df, fm, "reg", cidx, seed=s) for s in (1, 2)])
    base = rank_avg([pd.read_pickle(T.WORK / f"pred1_{name}_reg_all.pkl")] + [pd.read_pickle(T.WORK / f"pred2_{name}_reg_all_s{s}.pkl") for s in (1, 2)])
    mm0 = CB.month_points(cand)
    ew = CB.ew_ret(mk, mm0["d"].min())
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = mk["U"].index[-1]

    met_c, res_c, Wc, WSc = T.strat(mk, cand, ew, "후보", buffer=BUF)
    met_b, res_b, _, _ = T.strat(mk, base, ew, "시장 특징 없음", buffer=BUF)
    p(line(name, "후보(reg_mkt 평균)", met_c))
    p(line(name, "시장 특징 없음", met_b))

    # ① 단순 국면 전환 규칙
    rf = cand[["d", "code", "ret", "rk", "t1"]].merge(df[["d", "code", "beta", "r21", "hi52", "mom12_1", "mkt_tr", "vol60"]], on=["d", "code"], how="left")
    down = (rf["mkt_tr"] < 0).values
    s_down = (rf["beta"] + (1 - rf["r21"]) + (1 - rf["hi52"])) / 3
    s_up = (rf["mom12_1"] + rf["hi52"] + (1 - rf["beta"])) / 3
    rules = {"국면 전환 규칙": np.where(down, s_down, s_up),
             "하락 규칙만(항상)": s_down, "상승 규칙만(항상)": s_up,
             "국면 전환 규칙(5일 늦춘 국면)": None}
    lagtr = (mk["idx"].astype("float64") / mk["idx"].astype("float64").rolling(200, min_periods=200).mean() - 1).shift(5)
    down5 = (rf["d"].map(lagtr) < 0).values
    rules["국면 전환 규칙(5일 늦춘 국면)"] = np.where(down5, s_down, s_up)
    for tag, sc in rules.items():
        x = rf[["d", "code", "ret", "rk", "t1"]].copy()
        x["p"] = np.where(cand["p"].notna(), sc, np.nan)
        met, res, _, _ = T.strat(mk, x, ew, tag, buffer=BUF)
        met2, _, _, _ = T.strat(mk, x, ew, tag, buffer=BUF, cost_mult=2.0)
        met["비용 2배 연"] = met2["연수익(CAGR)"]
        OUT["rule"].append(met)
        p(line(name, tag, met) + f" 비용2배 {met['비용 2배 연']:.1%} IC {met['월 IC']:.3f}")
        if tag == "국면 전환 규칙":
            CUR.setdefault(name, {})["국면 전환 규칙"] = res["ret"]

    # ② 파라미터 주변값
    for tag, prm in [("잎 15", {"num_leaves": 15}), ("잎 63", {"num_leaves": 63}), ("나무 150", {"n_estimators": 150}), ("나무 600", {"n_estimators": 600})]:
        key = "reg_mkt_" + tag.replace(" ", "")
        pr = get(name, key, df, fm, "reg", cidx, prm=prm)
        met, _, _, _ = T.strat(mk, pr, ew, tag, buffer=BUF)
        OUT["param"].append(met)
        p(line(name, "주변값 " + tag, met) + f" IC {met['월 IC']:.3f}")
    # ③ 상위 5%·20%
    for q in (0.05, 0.2):
        met, _, _, _ = T.strat(mk, cand, ew, f"상위 {q:.0%}", q=q, buffer=max(BUF, q * 3))
        OUT["q"].append(met)
        p(line(name, f"상위 {q:.0%}", met))
    # ⑥ 손익분기 비용
    for cm in (0, 1, 2, 3, 4, 6):
        met, _, _, _ = T.strat(mk, cand, ew, f"비용 {cm}배", buffer=BUF, cost_mult=cm)
        OUT["be"].append({"시장": name, "비용배수": cm, "편도 비용": mk["cost"] * cm, "연수익": met["연수익(CAGR)"],
                          "동일가중 대비 알파": met["동일가중 대비 알파"], "t": met["동일가중 대비 t"]})
    be = pd.DataFrame([r for r in OUT["be"] if r["시장"] == name])
    a = be["동일가중 대비 알파"].values
    x = be["편도 비용"].values
    k = np.where(a <= 0)[0]
    bep = np.interp(0, a[::-1], x[::-1]) if len(k) else np.nan
    p(f"{name} 손익분기 편도 비용 ≈ {bep:.2%} (현재 {mk['cost']:.2%}), 비용별 알파 " + " ".join(f"{r['편도 비용']:.2%}:{r['동일가중 대비 알파']:+.1%}" for _, r in be.iterrows()))
    OUT["be"].append({"시장": name, "비용배수": "손익분기", "편도 비용": bep})
    # ④ 무작위 대조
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
    cg, sh = np.array(cg), np.array(sh)
    OUT["rnd"].append({"시장": name, "후보 연수익": met_c["연수익(CAGR)"], "무작위 연수익 중앙값": np.median(cg), "무작위 95% 분위": np.quantile(cg, 0.95),
                       "후보 백분위(연수익)": (cg < met_c["연수익(CAGR)"]).mean(), "후보 샤프": met_c["샤프"], "무작위 샤프 중앙값": np.median(sh),
                       "후보 백분위(샤프)": (sh < met_c["샤프"]).mean()})
    r = OUT["rnd"][-1]
    p(f"{name} 무작위 대조 200번: 연수익 중앙값 {r['무작위 연수익 중앙값']:.1%} 95% {r['무작위 95% 분위']:.1%} → 후보 {r['후보 연수익']:.1%} 백분위 {r['후보 백분위(연수익)']:.1%}, "
      f"샤프 중앙값 {r['무작위 샤프 중앙값']:.2f} → 후보 {r['후보 샤프']:.2f} 백분위 {r['후보 백분위(샤프)']:.1%}")
    CUR.setdefault(name, {})["무작위"] = cg
    # ⑤ 소수 쏠림(월말 표본 21일 수익 근사, 비용 전)
    hold = pd.concat([pd.DataFrame({"d": d, "code": w.index}) for d, w in Wc.items()])
    hold = hold.merge(mm[["d", "code", "ret"]], on=["d", "code"], how="left")
    allm = mm.groupby("d")["ret"].mean().rename("ewm")
    for cut in (0.0, 0.01, 0.05):
        h = hold.dropna(subset=["ret"])
        if cut:
            h = h[h["ret"] < h["ret"].quantile(1 - cut)]
        pm = h.groupby("d")["ret"].mean()
        ex = (pm - allm.reindex(pm.index))
        OUT["conc"].append({"시장": name, "제거": f"상위 {cut:.0%}", "월 초과 평균": ex.mean(), "연 환산": ex.mean() * 12,
                            "t": ex.mean() / ex.std() * np.sqrt(len(ex))})
        p(f"{name} 소수 쏠림 상위 {cut:.0%} 제거: 월 초과 {ex.mean():+.2%}(연 {ex.mean() * 12:+.1%}, t {OUT['conc'][-1]['t']:.2f})")
    # ⑧ 특정 해 제외
    rc = res_c["ret"]
    for lab, yrs in [("전체", []), ("2009 제외", [2009]), ("2025 제외", [2025]), ("2008~2009 제외", [2008, 2009]), ("2020 제외", [2020])]:
        m_ = ~rc.index.year.isin(yrs)
        a_, t_ = L.alpha_vs(rc[m_], ew.reindex(rc.index).fillna(0)[m_], mk["rf"])
        OUT["excl"].append({"시장": name, "구간": lab, "동일가중 대비 알파": a_, "t": t_})
        p(f"{name} {lab}: 동일가중 대비 {a_:+.1%}(t {t_:.2f})")
    # ⑨ 생존편향 점검
    lastp = mk["C"].apply(lambda s: s.last_valid_index())
    dl = lastp < (end - pd.Timedelta(days=60))
    hold["상폐"] = hold["code"].map(dl).fillna(False)
    hh = hold.dropna(subset=["ret"])
    OUT["delist"].append({"시장": name, "보유 종목·월 수": len(hh), "나중 상장폐지 비율": hh["상폐"].mean(),
                          "그 종목 다음 21일 평균": hh.loc[hh["상폐"], "ret"].mean(), "나머지 평균": hh.loc[~hh["상폐"], "ret"].mean(),
                          "유니버스 안 나중 상장폐지 비율": mm["code"].map(dl).fillna(False).mean()})
    r = OUT["delist"][-1]
    p(f"{name} 생존편향 점검: 보유 중 나중 상장폐지 {r['나중 상장폐지 비율']:.1%}(유니버스 {r['유니버스 안 나중 상장폐지 비율']:.1%}), 그 종목 다음 21일 {r['그 종목 다음 21일 평균']:+.2%} vs 나머지 {r['나머지 평균']:+.2%}")
    # ⑩ 연도별
    lv = base[["d", "code", "ret", "rk", "t1"]].merge(df[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = np.where(base["p"].notna(), 1 - lv["vol60"], np.nan)
    _, res_l, _, _ = T.strat(mk, lv.drop(columns="vol60"), ew, "저변동", buffer=BUF)
    bench = mk["bench"].reindex(rc.index).fillna(0)
    ser = {"후보": rc, "시장 특징 없음": res_b["ret"], "저변동 규칙": res_l["ret"], "국면 전환 규칙": CUR[name]["국면 전환 규칙"],
           "유니버스 동일가중": ew.reindex(rc.index).fillna(0), mk["bench_name"]: bench}
    for y in sorted(set(rc.index.year)):
        row = {"시장": name, "연도": y}
        for k_, s in ser.items():
            s = s[s.index.year == y]
            row[k_] = (1 + s).prod() - 1
        OUT["yr"].append(row)
    CUR[name].update({"ser": ser})
    _, _, icc = T.month_ic(cand)
    _, _, icb = T.month_ic(base)
    ICY[name] = pd.DataFrame({"후보": icc.groupby(icc.index.year).mean(), "시장 특징 없음": icb.groupby(icb.index.year).mean()})
    for k_, v in OUT.items():
        if v:
            pd.DataFrame(v).to_csv(T.OUT / f"4_{k_}.csv", index=False, encoding="utf-8-sig")

# 파일 이름 정리
ren = {"rule": "국면전환규칙", "param": "파라미터주변", "q": "분위", "rnd": "무작위대조", "conc": "소수쏠림", "be": "손익분기비용",
       "sel": "선택편향", "excl": "특정해제외", "delist": "생존편향점검", "yr": "최종_연도별"}
for k_, v in OUT.items():
    pd.DataFrame(v).to_csv(T.OUT / f"4_{ren[k_]}.csv", index=False, encoding="utf-8-sig")
    (T.OUT / f"4_{k_}.csv").unlink(missing_ok=True)

# 차트
for name in ["KR", "US"]:
    ser = CUR[name]["ser"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k_, s in ser.items():
        ax.plot((1 + s).cumprod(), label=k_, lw=2.2 if k_ == "후보" else 1.2)
    ax.set_yscale("log")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} — 누적 수익(로그, 비용 뒤, 상위 10%·버퍼 0.3)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(T.CHART / f"1_누적수익_{name}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ICY[name].plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} — 연도별 월 IC(예측 vs 다음 21일 수익 순위 상관)")
    fig.tight_layout()
    fig.savefig(T.CHART / f"2_연도별IC_{name}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(CUR[name]["무작위"], bins=30, color="gray", alpha=0.7, label="무작위 순위 200번")
    r = [x for x in OUT["rnd"] if x["시장"] == name][0]
    ax.axvline(r["후보 연수익"], color="r", lw=2, label=f"후보 {r['후보 연수익']:.1%}")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} — 무작위 대조(같은 버퍼 규칙)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(T.CHART / f"3_무작위대조_{name}.png", dpi=130)
    plt.close(fig)
tl = pd.read_csv(T.OUT / "3_국면별_고른종목특징.csv")
tl = tl[(tl["시장"] == "KR") & (tl["설정"].isin(["reg_mkt_avg3", "reg_all_avg3"]))]
cols = ["beta", "ivol", "vol60", "mom12_1", "r21", "hi52", "liq20", "mcap"]
lab = {"beta": "베타", "ivol": "잔차변동", "vol60": "60일 변동", "mom12_1": "12-1 모멘텀", "r21": "21일 수익", "hi52": "52주 고점 근접", "liq20": "거래대금", "mcap": "시가총액"}
fig, ax = plt.subplots(figsize=(11, 4.8))
xs = np.arange(len(cols))
for i, (_, r) in enumerate(tl.iterrows()):
    nm = ("시장 특징 있음" if r["설정"] == "reg_mkt_avg3" else "시장 특징 없음") + " · " + r["국면"]
    ax.bar(xs + i * 0.2 - 0.3, [r[c] - 0.5 for c in cols], width=0.2, label=nm)
ax.set_xticks(xs)
ax.set_xticklabels([lab[c] for c in cols])
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("상위 10% 평균 백분위 - 0.5")
ax.set_title("한국 — 국면(코스피 200일선 위/아래)별로 고르는 종목 성격")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(T.CHART / "4_국면별_고른종목_KR.png", dpi=130)
plt.close(fig)
imp = pd.read_csv(T.OUT / "1_중요도.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (nm, g) in zip(axs, imp.groupby("시장")):
    g = g.sort_values("이득 비중")
    ax.barh(g["특징"], g["이득 비중"])
    ax.set_title(f"{'한국' if nm == 'KR' else '미국'} 특징 중요도(2026 모델, 시장 특징 없음)")
fig.tight_layout()
fig.savefig(T.CHART / "5_특징중요도.png", dpi=130)
plt.close(fig)
be = pd.read_csv(T.OUT / "4_손익분기비용.csv")
be = be[be["비용배수"] != "손익분기"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for nm, g in be.groupby("시장"):
    ax.plot(g["편도 비용"].astype(float) * 100, g["동일가중 대비 알파"].astype(float) * 100, marker="o", label="한국" if nm == "KR" else "미국")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("편도 비용(%)")
ax.set_ylabel("동일가중 대비 알파(연 %)")
ax.set_title("거래비용에 따른 알파(후보, 버퍼 0.3)")
ax.legend()
fig.tight_layout()
fig.savefig(T.CHART / "6_비용민감도.png", dpi=130)
plt.close(fig)
p(f"끝 {time.time() - t0:.0f}초")
