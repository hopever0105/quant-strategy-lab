# -*- coding: utf-8 -*-
"""1회차(기본): 한국·미국, 주간 표본 × 가격 특징 10개, 레이블 2종(고정 기간 / 트리플 배리어), LightGBM
A) 검증 방법 비교(개발 구간 2001~2012): 섞은 K-fold / 섞지 않은 K-fold / purged K-fold(embargo 1%) AUC·순위 IC
   vs 진짜 표본 밖(2013~2026 walk-forward) AUC·순위 IC  → 어느 CV 가 표본 밖을 정직하게 맞히나
B) 전략: walk-forward(해마다 재학습, 학습 = 그 전 전부, t1 < 검증 시작 − 5거래일) → 월말 예측 상위 10% 동일가중, 월 리밸런싱
   비교: 유니버스 동일가중, 같은 모델의 롱숏(상위−하위 10%)
비용 편도 한국 0.25%·미국 0.10%. 벤치마크 코스피·SPY.
출력: results/1_*.csv, work/pred1_*.pkl, work/log1.txt
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import ml_cv as M

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(M.STRAT / "denoise_lab"))
import dn_lib as L   # noqa: E402

E = M.E
t0 = time.time()
PRM = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.5, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=8)
CVR, STR, LSR, ICR = [], [], [], []


def p(s):
    print(s, flush=True)


def fit_pred(Xtr, ytr, Xte, w=None):
    m = lgb.LGBMClassifier(**PRM).fit(Xtr, ytr > 0, sample_weight=w)
    return m.predict_proba(Xte)[:, 1], m


def build(mk, freq):
    ev = M.event_dates(mk, freq)
    X = M.price_features(mk, ev)
    return ev, X


def labeled(X, lb):
    df = X.merge(lb[["d", "code", "y", "ret", "t1"]], on=["d", "code"], how="inner")
    return df.dropna(subset=M.FEATS + ["y"]).sort_values(["d", "code"]).reset_index(drop=True)


def ic_of(df, s):
    g = pd.DataFrame({"d": df["d"].values, "s": s, "r": df["fwd"].values})
    ic = g.groupby("d").apply(lambda x: x["s"].rank().corr(x["r"].rank()) if len(x) > 20 else np.nan).dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic))


for name in ["KR", "US"]:
    mk = M.market(name)
    cost = mk["cost"]
    cidx = mk["C"].index
    ev, X = build(mk, "W")
    tb = pd.read_pickle(M.WORK / f"tb_W_{name}.pkl")
    fx = M.fixed_label(mk, ev, h=21)
    fx.to_pickle(M.WORK / f"fx_W_{name}.pkl")
    fwd = fx[["d", "code", "ret"]].rename(columns={"ret": "fwd"})        # 공통 평가 대상: 21일 뒤 수익
    p(f"=== {name}: 주간 표본 {len(X):,}, 고정 레이블 {len(fx):,}, 트리플 배리어 {len(tb):,}  ({time.time() - t0:.0f}초)")
    for lab, lb in [("고정 기간", fx), ("트리플 배리어", tb)]:
        df = labeled(X, lb).merge(fwd, on=["d", "code"], how="left")
        Xa, ya = df[M.FEATS].values, df["y"].values
        # ---- A) CV 비교 (개발 구간 2001~2012)
        dev = np.where((df["d"] >= "2001-01-01") & (df["d"] < "2013-01-01"))[0]
        dd = df.iloc[dev].reset_index(drop=True)
        Xd, yd = Xa[dev], ya[dev]
        for cvlab, gen in [("섞은 K-fold", M.shuffled_kfold(len(dd), 5)),
                           ("섞지 않은 K-fold", M.PurgedKFold(5, 0.0, purge=False).split(dd["d"], dd["t1"])),
                           ("purged K-fold", M.PurgedKFold(5, 0.01).split(dd["d"], dd["t1"]))]:
            aucs, oof = [], np.full(len(dd), np.nan)
            for tr, te in gen:
                pr, _ = fit_pred(Xd[tr], yd[tr], Xd[te])
                oof[te] = pr
                aucs.append(M.auc(yd[te], pr))
            icm, ict = ic_of(dd, oof)
            CVR.append({"시장": name, "레이블": lab, "검증": cvlab, "구간": "2001~2012", "AUC": np.mean(aucs), "AUC 최소": np.min(aucs),
                        "순위 IC": icm, "IC t": ict})
            p(f"  [{lab}] {cvlab}: AUC {np.mean(aucs):.4f}, 21일 수익 순위 IC {icm:.4f} (t {ict:.1f})")
        # ---- 진짜 표본 밖: walk-forward 해마다 (2005~), 학습 2001~
        base = np.where(df["d"] >= "2001-01-01")[0]
        db = df.iloc[base].reset_index(drop=True)
        Xb, yb = Xa[base], ya[base]
        pred = np.full(len(db), np.nan)
        for tr, te, y in M.walk_forward(db["d"], db["t1"], range(2005, 2027), embargo_days=5, cidx=cidx):
            pr, _ = fit_pred(Xb[tr], yb[tr], Xb[te])
            pred[te] = pr
        db["p"] = pred
        db.to_pickle(M.WORK / f"pred1_{name}_{lab}.pkl")
        for seg, a, b in [("2005~2012", "2005-01-01", "2013-01-01"), ("2013~2026", "2013-01-01", "2027-01-01")]:
            m = (db["d"] >= a) & (db["d"] < b) & db["p"].notna()
            s = db[m]
            icm, ict = ic_of(s, s["p"].values)
            CVR.append({"시장": name, "레이블": lab, "검증": "walk-forward(표본 밖)", "구간": seg, "AUC": M.auc(s["y"], s["p"]),
                        "AUC 최소": np.nan, "순위 IC": icm, "IC t": ict})
            p(f"  [{lab}] walk-forward {seg}: AUC {M.auc(s['y'], s['p']):.4f}, 순위 IC {icm:.4f} (t {ict:.1f})")
        # ---- B) 전략: 월말 예측(그 달 마지막 주간 표본 = 월말) 상위 10%
        db["m"] = db["d"].dt.to_period("M")
        last = db.groupby("m")["d"].transform("max")
        mm = db[(db["d"] == last) & db["p"].notna()]
        rebal = sorted(mm["d"].unique())
        W, WL, WS = {}, {}, {}
        for d, g in mm.groupby("d"):
            g = g.sort_values("p")
            n = max(int(len(g) * 0.1), 5)
            top, bot = g["code"].iloc[-n:], g["code"].iloc[:n]
            W[d] = pd.Series(1.0 / n, index=top.values)
            WS[d] = pd.Series(1.0 / n, index=bot.values)
        Rr = mk["R"].astype("float64").fillna(0.0)
        end = mk["U"].index[-1]
        res = E.backtest(Rr, mk["rf"], W, cost=cost, end=end)
        resb = E.backtest(Rr, mk["rf"], WS, cost=cost, end=end)
        pp = L.dm_prep(mk, mk["C"].ffill())
        uni = {t: u for t, u in pp["uni"].items() if t >= rebal[0]}
        ew = E.backtest(Rr, mk["rf"], {t: pd.Series(1.0 / len(u), index=u) for t, u in uni.items() if len(u)}, cost=cost, end=end)
        r = res["ret"]
        met = E.metrics(r, mk["rf"], bench=mk["bench"], turn=res["turn"], trades=res["trades"], name=f"{name} {lab} 상위10%")
        a_ew, t_ew = L.alpha_vs(r, ew["ret"], mk["rf"])
        met.update({"시장": name, "레이블": lab, "동일가중 대비 알파": a_ew, "동일가중 대비 t": t_ew,
                    "동일가중 연수익": E.metrics(ew["ret"], mk["rf"])["연수익(CAGR)"]})
        STR.append(met)
        ls = E.to_month(res["gross"]) - E.to_month(resb["gross"].reindex(res["gross"].index).fillna(0))
        mls, tls = E.nw_t(ls)
        to = (res["turn"].mean() + resb["turn"].mean())
        LSR.append({"시장": name, "레이블": lab, "롱숏 월평균(비용 전)": mls, "롱숏 t": tls, "롱숏 연(비용 전)": mls * 12,
                    "롱숏 연(비용 뒤, 다리마다 2×회전율×편도)": (mls - 2 * to * cost) * 12, "상위 월 회전율(편도)": res["turn"].mean()})
        p(f"  [{lab}] 상위 10%: 연 {met['연수익(CAGR)']:.1%}, 샤프 {met['샤프']:.2f}, MDD {met['최대낙폭']:.0%}, 지수 알파 {met['알파(연)']:+.1%}(t {met['알파 t']:.2f}), "
          f"동일가중({met['동일가중 연수익']:.1%}) 대비 {a_ew:+.1%}(t {t_ew:.2f}), 회전율 {met.get('연 회전율(편도)', 0):.1f} / 롱숏 월 {mls:+.2%}(t {tls:.2f})")
        pd.to_pickle({"top": res, "bot": resb, "ew": ew}, M.WORK / f"bt1_{name}_{lab}.pkl")
        p(f"    ({time.time() - t0:.0f}초)")

pd.DataFrame(CVR).to_csv(M.OUT / "1_검증방법비교.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(STR).to_csv(M.OUT / "1_전략.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(LSR).to_csv(M.OUT / "1_롱숏.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
