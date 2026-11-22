# -*- coding: utf-8 -*-
"""일목 확장 실험: (E) 11개 지수 돌려 담기(원화 기준), (G) 머신러닝(일목·거래량·거시 특징)

python extra.py → results/rotation_*.csv, ml_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import backtest as bt
import data
import ichimoku as ic
from run import bars_and_returns

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
COST = 0.001


# ------------------------------------------------------------ 공통 패널
def panel(d):
    """지수별 주봉 특징·수익(현지·원화)·현금"""
    P = {}
    for t in d["index"]:
        b, r_idx, r_cash, mac, cur, per = bars_and_returns(d, t, "W")
        strat, I = ic.strategies(b, mac, cur)
        fxr = (d["fx_usd"][cur] / d["fx_usd"]["KRW"])
        fxr = fxr.reindex(fxr.index.union(b.index)).ffill().reindex(b.index)
        r_krw = (1 + r_idx) * (fxr / fxr.shift(1)) - 1
        c, v = b["c"], b["v"].where(b["v"] > 0)
        thick = (I["top"] - I["bot"])
        ob = ic.obv(b)
        OI = ic.ichimoku(pd.DataFrame({"h": ob, "l": ob, "c": ob, "v": b["v"]}), (9, 26, 52))
        f = pd.DataFrame({
            "기준선 이격": c / I["kij"] - 1, "전환선 이격": c / I["ten"] - 1, "구름 상단 이격": c / I["top"] - 1,
            "구름 하단 이격": c / I["bot"] - 1, "구름 두께": thick / c, "전환-기준": I["ten"] / I["kij"] - 1,
            "후행스팬(26주 수익)": c / I["c_lag"] - 1, "앞 구름 색": I["sa_now"] / I["sb_now"] - 1,
            "4주 수익": c / c.shift(4) - 1, "13주 변동성": r_idx.rolling(13).std() * np.sqrt(52),
            "40주선 이격": c / c.rolling(40).mean() - 1,
            "거래량 비율": v / v.rolling(52, min_periods=26).mean(),
            "OBV 구름 위치": (ob - OI["bot"]) / (OI["top"] - OI["bot"]).replace(0, np.nan),
            "VIX 10일": mac["VIX10"], "장단기 금리차": mac["T10Y3M"], "BAA 13주 변화": mac["BAA_chg"],
            "NFCI": mac["NFCI"], "삼의 법칙": mac["SAHM"], "달러인덱스 52주 이격": mac["DXY_gap"],
            "통화 52주 이격": mac["FX_gap"] if cur != "USD" else 0.0,
        }, index=b.index)
        ready = I["top"].notna() & I["kij"].notna()
        P[t] = {"f": f[ready], "r": r_idx, "r_krw": r_krw, "cash": r_cash, "cur": cur,
                "s01": strat["S01"][1], "z1": strat["Z1"][1], "kgap": (c / I["kij"] - 1), "mom26": c / c.shift(26) - 1,
                "start": ready[ready].index[0]}
    return P


# ------------------------------------------------------------ E 돌려 담기
def rotation(d, P):
    idx = sorted(set().union(*[set(p["r_krw"].index) for p in P.values()]))
    idx = pd.DatetimeIndex(idx)
    idx = idx[idx >= pd.Timestamp("1990-01-05")]
    R = pd.DataFrame({t: p["r_krw"].reindex(idx) for t, p in P.items()})
    avail = pd.DataFrame({t: (idx > p["start"]) & p["r_krw"].reindex(idx).notna() for t, p in P.items()}, index=idx)
    S01 = pd.DataFrame({t: p["s01"].reindex(idx).fillna(0) for t, p in P.items()})
    Z1 = pd.DataFrame({t: p["z1"].reindex(idx).fillna(0) for t, p in P.items()})
    KG = pd.DataFrame({t: p["kgap"].reindex(idx) for t, p in P.items()})
    M26 = pd.DataFrame({t: p["mom26"].reindex(idx) for t, p in P.items()})
    kr = d["rate"]["KR"].reindex(d["rate"].index.union(idx)).ffill().reindex(idx)
    cash = (kr.shift(1) / 100 / 52).fillna(0)

    def topn(elig, score, n):
        s = score.where(elig & avail)
        rk = s.rank(axis=1, ascending=False)
        w = (rk <= n).astype(float) / n
        return w

    W = {
        "R1 구름 위 + 기준선 이격 상위 3": topn(S01 > 0, KG, 3),
        "R2 구름 위 지수 전부 동일가중(최대 1/3씩)": (S01.where(avail, 0) > 0).astype(float).div(
            np.maximum((S01.where(avail, 0) > 0).sum(axis=1), 3), axis=0),
        "R3 기준선 이격 상위 3(필터 없음)": topn(pd.DataFrame(True, index=idx, columns=R.columns), KG, 3),
        "R4 비교: 40주선 위 + 26주 수익 상위 3": topn(Z1 > 0, M26, 3),
        "R5 비교: 26주 수익 상위 3(필터 없음)": topn(pd.DataFrame(True, index=idx, columns=R.columns), M26, 3),
        "보유: 11개 지수 동일가중": avail.astype(float).div(avail.sum(axis=1), axis=0),
    }
    rows, eqs, yrs = [], {}, {}
    for name, w in W.items():
        w = w.fillna(0)
        wl = w.shift(1).fillna(0)
        turn = (wl - wl.shift(1).fillna(0)).abs().sum(axis=1)
        r = (wl * R.fillna(0)).sum(axis=1) + (1 - wl.sum(axis=1)) * cash - COST * turn
        r = r[r.index >= pd.Timestamp("1991-01-04")]
        m = bt.metrics(r, cash, per=52)
        yrs[name] = m.pop("_연도별")
        m["투자비중"] = wl.sum(axis=1).reindex(r.index).mean()
        m["회전율(연)"] = turn.reindex(r.index).sum() / (len(r) / 52)
        rows.append({"전략": name, **m})
        eqs[name] = (1 + r).cumprod()
    for t, nm in [("^KS11", "보유: 코스피(원화)"), ("^GSPC", "보유: S&P500(원화)")]:
        r = R[t].where(avail[t])
        r = r[r.index >= pd.Timestamp("1991-01-04")].dropna()
        m = bt.metrics(r, cash, per=52)
        yrs[nm] = m.pop("_연도별")
        rows.append({"전략": nm, **m, "투자비중": 1.0})
        eqs[nm] = (1 + r).cumprod()
    # 보유 대비 알파 t
    base = W["보유: 11개 지수 동일가중"]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotation_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yrs).to_csv(OUT / "rotation_yearly.csv", encoding="utf-8-sig")
    pd.DataFrame(eqs).to_csv(OUT / "rotation_equity.csv", encoding="utf-8-sig")
    return out


# ------------------------------------------------------------ G 머신러닝
def ml(d, P, h=4):
    rows = []
    for t, p in P.items():
        f = p["f"].copy()
        r, c = p["r"], p["cash"]
        fut = (1 + r).rolling(h).apply(np.prod, raw=True).shift(-h) - (1 + c).rolling(h).apply(np.prod, raw=True).shift(-h)
        f["_y"] = (fut.reindex(f.index) > 0).astype(float).where(fut.reindex(f.index).notna())
        f["_t"] = t
        rows.append(f)
    D = pd.concat(rows).sort_index()
    feats = [c for c in D.columns if not c.startswith("_")]
    preds = {}
    for name, mk in [("로지스틱", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))),
                     ("부스팅", lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                     min_samples_leaf=200, random_state=0))]:
        pr = []
        for Y in range(2000, 2027):
            cut = pd.Timestamp(f"{Y}-01-01")
            tr = D[(D.index < cut - pd.Timedelta(weeks=h)) & D["_y"].notna()]
            te = D[(D.index >= cut) & (D.index < pd.Timestamp(f"{Y + 1}-01-01"))]
            if len(te) == 0:
                continue
            Xtr, Xte = tr[feats], te[feats]
            if name == "로지스틱":
                med = Xtr.median()
                Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
            m = mk().fit(Xtr, tr["_y"])
            pr.append(pd.DataFrame({"_t": te["_t"], "p": m.predict_proba(Xte)[:, 1], "_y": te["_y"]}, index=te.index))
        preds[name] = pd.concat(pr)
    # 지수별 타이밍 성과 (2000~)
    res, rets = [], {}
    for t, p in P.items():
        r_idx, r_cash = p["r"], p["cash"]
        sl = r_idx.index >= pd.Timestamp("2000-01-07")
        ri, rc = r_idx[sl].fillna(0), r_cash[sl]
        rets[t] = {"BH": ri, "_cash": rc}
        mb = bt.metrics(ri, rc, per=52)
        mb.pop("_연도별")
        res.append({"지수": t, "전략": "보유", **mb})
        cands = {"Z1 40주선": p["z1"], "S01 구름": p["s01"]}
        for name, pr in preds.items():
            q = pr[pr["_t"] == t]["p"]
            cands[f"{name} p>0.5"] = (q > 0.5).astype(float)
            cands[f"{name} 확률 비중"] = ((q - 0.4) / 0.2).clip(0, 1)
        for nm, pos in cands.items():
            pos = pos.reindex(ri.index).fillna(0)
            r, wl, turn = bt.run(pos, ri, rc, COST)
            m = bt.metrics(r, rc, wl, turn, per=52, bench=ri)
            m.pop("_연도별")
            res.append({"지수": t, "전략": nm, **m})
            rets[t][nm] = r
    res = pd.DataFrame(res)
    res.to_csv(OUT / "ml_by_index.csv", index=False, encoding="utf-8-sig")
    # 동일가중 요약
    cash = pd.DataFrame({t: v["_cash"] for t, v in rets.items()}).mean(axis=1)
    bh = pd.DataFrame({t: v["BH"] for t, v in rets.items()}).mean(axis=1)
    z1 = pd.DataFrame({t: v["Z1 40주선"] for t, v in rets.items()}).mean(axis=1)
    rows = []
    for nm in res["전략"].unique():
        key = "BH" if nm == "보유" else nm
        e = pd.DataFrame({t: v[key] for t, v in rets.items()}).mean(axis=1)
        ex = e - cash
        g = res[res["전략"] == nm]
        a, tt = bt.nw_t(ex.values, (bh - cash).values), None
        from compare import ols_t
        _, t2 = ols_t(ex.values, [(bh - cash).values, (z1 - cash).values])
        eq = (1 + e).cumprod()
        rows.append({"전략": nm, "동일가중 샤프": ex.mean() / ex.std() * np.sqrt(52), "동일가중 연수익률": eq.iloc[-1] ** (52 / len(e)) - 1,
                     "동일가중 최대낙폭": (eq / eq.cummax() - 1).min(), "알파t(보유 대비)": a,
                     "알파t(보유+40주선 대비)": t2, "샤프 중앙값": g["샤프"].median(),
                     "투자비중 중앙값": g["투자비중"].median() if "투자비중" in g else 1.0,
                     "매매(연) 중앙값": g["매매(연)"].median() if "매매(연)" in g else 0.0})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "ml_summary.csv", index=False, encoding="utf-8-sig")
    # 특징 중요도(로지스틱 계수, 전체 기간 학습: 설명용)
    tr = D[D["_y"].notna()]
    X = tr[feats].fillna(tr[feats].median())
    lm = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X, tr["_y"])
    coef = pd.Series(lm[-1].coef_[0], index=feats).sort_values(key=abs, ascending=False)
    coef.to_csv(OUT / "ml_logit_coef.csv", encoding="utf-8-sig", header=["표준화 계수"])
    # 예측력: 확률과 다음 4주 결과의 AUC (연도별 표본 밖)
    from sklearn.metrics import roc_auc_score
    auc = {}
    for name, pr in preds.items():
        j = pr[pr["_y"].notna()]
        auc[name] = roc_auc_score(j["_y"], j["p"])
    pd.Series(auc).to_csv(OUT / "ml_auc.csv", encoding="utf-8-sig", header=["표본 밖 AUC"])
    return s, coef, auc


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = data.load()
    P = panel(d)
    print(rotation(d, P).drop(columns=["시작", "끝"]).round(3).to_string())
    s, coef, auc = ml(d, P)
    print(s.round(3).to_string())
    print(coef.round(3).head(12).to_string())
    print(auc)
