# -*- coding: utf-8 -*-
"""예측 섞기·중립화·대리 수식 → work/pred_<새 태그>_<시장>.pkl (eval_cli·analyze 가 그대로 읽음)
python combo.py <모드> [시장들]
모드
  ens      : ens_ll = 순위 평균(LSTM base, 요약값 로지스틱) / lstm_lv = 순위 평균(LSTM base, 20일 저변동)
  resid    : lstm_res = 날짜별 LSTM 순위를 20일 변동성 순위에 회귀한 잔차(저변동 중립) / lseq_res 요약값 로지스틱도 같은 방식
             lstm_res2 = LSTM 순위를 마지막 날 지표 15개 백분위에 회귀한 잔차(지표 선형 결합으로 설명 안 되는 부분)
  surr     : sur15 = 대리 수식 — 그해 1월 1일 전 월말들의 'LSTM 예측 순위 ~ 마지막 날 지표 15개' 평균 계수(확장 창)로 만든 점수(표본 밖)
             brain = 고정 수식(2005~2012 대리 계수에서 |t| 큰 지표 5개를 부호·크기 반올림해 고정, 2013~ 은 완전 표본 밖) — 계수는 results/3_brain_수식.csv
"""
import sys

import numpy as np
import pandas as pd

import ls_lib as I

sys.stdout.reconfigure(encoding="utf-8")
mode = sys.argv[1]
names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["KR", "US"]
C, CB = I.C, I.CB
START = pd.Timestamp("2005-01-01")


def load(tg, name):
    if tg == "lowvol":
        m = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
        pr = m[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
        pr["p"] = -m["vol20"]
        return pr[pr["d"] >= START]
    return pd.read_pickle(I.WORK / f"pred_{tg}_{name}.pkl")


def rk(s, d):
    return s.groupby(d).rank(pct=True)


def save(pr, tag, name):
    pr = pr[pr["p"].notna()].reset_index(drop=True)
    pd.to_pickle(pr, I.WORK / f"pred_{tag}_{name}.pkl")
    I.p(f"  저장 pred_{tag}_{name}.pkl ({len(pr):,})")


def resid(y, X, d):
    out = pd.Series(np.nan, index=y.index)
    for _, ix in y.groupby(d).groups.items():
        yy = y.loc[ix].values
        xx = np.c_[np.ones(len(ix)), X.loc[ix].values]
        ok = np.isfinite(yy) & np.isfinite(xx).all(1)
        if ok.sum() < 30:
            continue
        b, *_ = np.linalg.lstsq(xx[ok], yy[ok], rcond=None)
        r = np.full(len(ix), np.nan)
        r[ok] = yy[ok] - xx[ok] @ b
        out.loc[ix] = r
    return out


rows = []
for name in names:
    mk = C.market(name)
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    base = load("base", name)
    key = meta[["d", "code"]].reset_index().rename(columns={"index": "gi"})
    if mode == "ens":
        for tg2, new in [("logitseq", "ens_ll"), ("lowvol", "lstm_lv")]:
            o = load(tg2, name)[["d", "code", "p"]].rename(columns={"p": "q"})
            m = base.merge(o, on=["d", "code"], how="inner")
            m["p"] = rk(m["p"], m["d"]) + rk(m["q"], m["d"])
            save(m.drop(columns="q"), new, name)
    elif mode == "resid":
        G = I.grids(mk, meta, name)
        for tg, new in [("base", "lstm_res"), ("logitseq", "lseq_res")]:
            pr = load(tg, name).merge(meta[["d", "code", "vol20"]], on=["d", "code"], how="left")
            y = rk(pr["p"], pr["d"])
            X = rk(pr["vol20"], pr["d"]).to_frame()
            pr["p"] = resid(y, X, pr["d"])
            save(pr.drop(columns="vol20"), new, name)
        pr = base.merge(key, on=["d", "code"], how="left")
        gi = pr["gi"].values.astype(int)
        order = np.argsort(gi)
        last = np.empty((len(pr), len(I.IND)), dtype=np.float32)
        last[order] = np.asarray(G[gi[order]], dtype=np.float32)[:, :, -1]
        X = pd.DataFrame(last, index=pr.index, columns=I.IND)
        pr["p"] = resid(rk(pr["p"], pr["d"]), X, pr["d"])
        save(pr.drop(columns="gi"), "lstm_res2", name)
    elif mode == "tree":
        # 1-4(ml_tree_rank) LightGBM 순위 회귀 + 시장 국면 특징, 시드 3개(pred2 reg_mkt·pred3 reg_mkt_s1·s2) 순위 평균 = 장부 1장 37번 모델
        TW = I.STRAT / "ml_tree_rank" / "work"
        fs = [TW / f"pred2_{name}_reg_mkt.pkl", TW / f"pred3_{name}_reg_mkt_s1.pkl", TW / f"pred3_{name}_reg_mkt_s2.pkl"]
        tl = None
        for k, f in enumerate(fs):
            x = pd.read_pickle(f)[["d", "code", "p"]]
            x["p"] = x.groupby("d")["p"].rank(pct=True)
            tl = x.rename(columns={"p": f"t{k}"}) if tl is None else tl.merge(x.rename(columns={"p": f"t{k}"}), on=["d", "code"])
        tl["q"] = tl[["t0", "t1", "t2"]].mean(1)
        tl["code"] = tl["code"].astype(str)
        b2 = base.copy()
        b2["code"] = b2["code"].astype(str)
        m = b2.merge(tl[["d", "code", "q"]], on=["d", "code"], how="inner")
        I.p(f"  [1-4 맞춤] {name}: CNN 표본 {len(base):,} 중 1-4 예측과 겹침 {len(m):,}")
        t_only = m.copy()
        t_only["p"] = t_only["q"]
        save(t_only.drop(columns="q"), "lgbm", name)
        m["p"] = rk(m["p"], m["d"]) + m.groupby("d")["q"].rank(pct=True)
        save(m.drop(columns="q"), "lstm_lgbm", name)
        lv = load("lowvol", name)[["d", "code", "p"]].rename(columns={"p": "v"})
        lv["code"] = lv["code"].astype(str)
        m2 = t_only.merge(lv, on=["d", "code"], how="inner")
        m2["p"] = rk(m2["p"], m2["d"]) + rk(m2["v"], m2["d"])
        save(m2.drop(columns="v"), "lgbm_lv", name)
    elif mode == "surr":
        G = I.grids(mk, meta, name)
        pr = base.merge(key, on=["d", "code"], how="left")
        gi = pr["gi"].values.astype(int)
        order = np.argsort(gi)
        last = np.empty((len(pr), len(I.IND)), dtype=np.float32)
        last[order] = np.asarray(G[gi[order]], dtype=np.float32)[:, :, -1]
        X = pd.DataFrame(last - 0.5, index=pr.index, columns=I.IND)
        mp = CB.month_points(pr[["d", "code", "p"]].copy())
        mpi = pr.reset_index().merge(mp[["d", "code"]], on=["d", "code"])["index"].values
        coefs = {}
        for d, ix in pr.loc[mpi].groupby("d").groups.items():
            yy = pr.loc[ix, "p"].rank(pct=True).values - 0.5
            xx = np.c_[np.ones(len(ix)), X.loc[ix].values]
            b, *_ = np.linalg.lstsq(xx, yy, rcond=None)
            coefs[d] = b[1:]
        cf = pd.DataFrame(coefs, index=I.IND).T.sort_index()
        # 확장 창 대리 점수: 그해 1월 1일 전 월말 계수 평균
        score = pd.Series(np.nan, index=pr.index)
        for y in sorted(pr["d"].dt.year.unique()):
            past = cf[cf.index < pd.Timestamp(f"{y}-01-01")]
            if len(past) < 12:
                continue
            ix = pr.index[pr["d"].dt.year == y]
            score.loc[ix] = X.loc[ix].values @ past.mean().values
        out = pr.drop(columns="gi").copy()
        out["p"] = score
        save(out, "sur15", name)
        # 고정 수식: 2005~2012 계수 t 상위 5개
        pre = cf[cf.index < pd.Timestamp("2013-01-01")]
        t = pre.mean() / pre.std() * np.sqrt(len(pre))
        top = t.abs().sort_values(ascending=False).index[:5]
        w = (pre.mean()[top] / pre.mean()[top].abs().max()).round(1)
        for k in top:
            rows.append({"시장": name, "지표": k, "2005~2012 대리 계수 평균": pre.mean()[k], "t": t[k], "수식 가중(최대 1로 맞춰 반올림)": w[k]})
        I.p(f"  [수식] {name}: " + " + ".join(f"{w[k]:+.1f}·rank({k})" for k in top))
        out2 = pr.drop(columns="gi").copy()
        out2["p"] = X[top].values @ w.values
        save(out2, "brain", name)
if rows:
    pd.DataFrame(rows).to_csv(I.OUT / "3_brain_수식.csv", index=False, encoding="utf-8-sig")
