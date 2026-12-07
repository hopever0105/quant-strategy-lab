# -*- coding: utf-8 -*-
"""BRAIN ⑨ KNN·SVM 다음 달 종목 수익 순위 예측 + 비슷한 과거 국면 — 공통 코드 (1-5)

재사용(규칙 9: 쓰기 전에 step0_check.py 로 기준값 점검)
- ml_tree_rank/tr_lib.py : 주간 표본·특징(가격 10 + 추가 7 + 한국 시가총액 + 시장 3)·목표(다음 21일 수익 날짜별 순위)·
                           월 리밸런싱 상위 10%(버퍼)·평가(strat)·월 IC. 표본 캐시 ml_tree_rank/work/df_W_*.pkl
- ml_cv_label/ml_cv.py·cv_bt.py : walk-forward(purge·embargo 5거래일)·백테스트·요인 회귀

계산을 줄이려고 예측은 '월 마지막 주간 표본일'(리밸런싱 날짜)에만 한다. 학습은 1-4 와 같은 주간 표본 전체(또는 부분 표본).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "ml_tree_rank"))
import tr_lib as T     # noqa: E402

M, E, CB, L, D = T.M, T.E, T.CB, T.L, T.D
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
TRW = STRAT / "ml_tree_rank" / "work"


def p(s):
    print(s, flush=True)


def month_mask(df):
    """월마다 마지막 주간 표본일 행(= cv_bt.month_points 가 고르는 날짜)"""
    m = df["d"].dt.to_period("M")
    last = df.groupby(m)["d"].transform("max")
    return (df["d"] == last).values


def frame(mk):
    df = T.base_frame(mk)
    df["is_m"] = month_mask(df)
    return df


def _out(db, pred):
    out = db[["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = pred
    return out


def _std_mkt(Xtr, Xte, cols, mcols):
    """시장 특징(순위 아님)은 학습 표본 평균·표준편차로 표준화해 0~1 순위 특징과 비슷한 크기(표준편차 약 0.29)로"""
    if not mcols:
        return Xtr, Xte
    Xtr = Xtr.copy()
    Xte = Xte.copy()
    for c in mcols:
        j = cols.index(c)
        mu, sd = np.nanmean(Xtr[:, j]), np.nanstd(Xtr[:, j])
        Xtr[:, j] = (Xtr[:, j] - mu) / sd * 0.29 + 0.5
        Xte[:, j] = (Xte[:, j] - mu) / sd * 0.29 + 0.5
    return Xtr, Xte


def prep_X(db, feats):
    """결측(한국 amihud 0.4% 등)은 0.5(중간 순위)로 채움 — KNN·SVM 은 결측을 못 다룸"""
    X = db[feats].values.astype("float32")
    for j, f in enumerate(feats):
        if f in T.MKTF:
            continue
        col = X[:, j]
        col[~np.isfinite(col)] = 0.5
    return X


def wf_knn(df, feats, cidx, ks=(50, 200, 1000), years=range(2005, 2027), start="2001-01-01", target="rk",
           max_train=None, seed=0, col_w=None, mkt_scale=1.0, log=None):
    """KNN 회귀: 해마다 학습 표본(t1 < 검증 해 시작 − 5거래일)에서 월말 표본마다 가장 가까운 max(ks) 개 이웃을 찾고
    k 마다 이웃 목표 평균. 반환 {k: 표본 DataFrame(p 는 월말 행만)}"""
    from sklearn.neighbors import NearestNeighbors
    m0 = (df["d"] >= start).values
    db = df[m0].reset_index(drop=True)
    X = prep_X(db, feats)
    mcols = [f for f in feats if f in T.MKTF]
    y = db[target].values.astype("float64")
    ism = db["is_m"].values
    K = max(ks)
    preds = {k: np.full(len(db), np.nan) for k in ks}
    rng = np.random.default_rng(seed)
    for tr, te, yr in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx):
        t0 = time.time()
        te = te[ism[te]]
        if max_train is not None and len(tr) > max_train:
            tr = np.sort(rng.choice(tr, max_train, replace=False))
        Xtr, Xte = _std_mkt(X[tr], X[te], feats, mcols)
        if mcols and mkt_scale != 1.0:
            for c in mcols:
                j = feats.index(c)
                Xtr[:, j] = (Xtr[:, j] - 0.5) * mkt_scale + 0.5
                Xte[:, j] = (Xte[:, j] - 0.5) * mkt_scale + 0.5
        if col_w is not None:
            w = np.asarray(col_w[yr], dtype="float32")      # 해마다 축 가중(0 = 그 특징 뺌), 그해 이전 자료로만 정함
            Xtr = Xtr * w
            Xte = Xte * w
        nn = NearestNeighbors(n_neighbors=K, algorithm="brute", n_jobs=8).fit(Xtr)
        dist, idx = nn.kneighbors(Xte)
        yt = y[tr][idx]
        for k in ks:
            preds[k][te] = yt[:, :k].mean(axis=1)
        if log:
            log(f"  KNN {yr}: 학습 {len(tr):,} 예측 {len(te):,} {time.time() - t0:.0f}초")
    return {k: _out(db, preds[k]) for k in ks}


def wf_svr(df, feats, cidx, kind="rbf", n_sub=20000, C=1.0, eps=0.05, gamma="scale", years=range(2005, 2027),
           start="2001-01-01", target="rk", seed=0, log=None):
    """SVR: rbf = 학습 표본에서 무작위 n_sub 개(시드 고정)로 RBF 커널 SVR, lin = 전체 표본 선형 SVR(ε-무감 손실)"""
    from sklearn.svm import SVR, LinearSVR
    m0 = (df["d"] >= start).values
    db = df[m0].reset_index(drop=True)
    X = prep_X(db, feats)
    mcols = [f for f in feats if f in T.MKTF]
    y = db[target].values.astype("float64")
    ism = db["is_m"].values
    pred = np.full(len(db), np.nan)
    rng = np.random.default_rng(seed)
    for tr, te, yr in M.walk_forward(db["d"], db["t1"], years, embargo_days=5, cidx=cidx):
        t0 = time.time()
        te = te[ism[te]]
        if kind == "rbf" and len(tr) > n_sub:
            tr = np.sort(rng.choice(tr, n_sub, replace=False))
        Xtr, Xte = _std_mkt(X[tr], X[te], feats, mcols)
        if kind == "rbf":
            m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=gamma, cache_size=2000).fit(Xtr, y[tr])
        else:
            m = LinearSVR(C=C, epsilon=eps, loss="epsilon_insensitive", dual=True, max_iter=5000, random_state=seed,
                          intercept_scaling=1.0).fit(Xtr - 0.5, y[tr])
            Xte = Xte - 0.5
        pred[te] = m.predict(Xte)
        if log:
            log(f"  SVR-{kind} {yr}: 학습 {len(tr):,} 예측 {len(te):,} {time.time() - t0:.0f}초")
    return _out(db, pred)


# ------------------------------------------------------------- 비슷한 과거 국면(날짜 이웃)
def date_table(mk, df, feats):
    """주간 표본일마다: 시장 상태 4개 + 특징별 예측력(특징 순위와 다음 21일 수익 순위의 상관) + 그날 표본의 t1 최댓값"""
    name = mk["name"]
    fn = WORK / f"dt_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    CF = mk["C"].ffill().astype("float64")
    r21 = (CF / CF.shift(21) - 1).where(mk["U"])
    disp = r21.std(axis=1)                       # 종목 간 21일 수익 흩어짐(그날까지)
    g = df.groupby("d")
    st = g[["mkt_tr", "mkt_v60", "mkt_r21"]].first()
    st["disp21"] = disp.reindex(st.index)
    t1m = g["t1"].max()
    ics = {}
    for d, x in g:
        rk = x["rk"].values
        row = {}
        for f in feats:
            v = x[f].values
            ok = np.isfinite(v)
            row[f] = np.corrcoef(v[ok], rk[ok])[0, 1] if ok.sum() > 30 else np.nan
        ics[d] = row
    ic = pd.DataFrame.from_dict(ics, orient="index")
    out = pd.concat([st, t1m.rename("t1max"), ic.add_prefix("ic_")], axis=1)
    out.index.name = "d"
    pd.to_pickle(out, fn)
    return out


def regime_knn(df, dtab, feats, cidx, k=20, state=("mkt_tr", "mkt_v60", "mkt_r21", "disp21"), start="2005-01-01",
               min_hist=150, weight="ic", shuffle_seed=None, lag_state=0, use_all=False, decay=None, log=None):
    """월말 표본일 d0 마다: 이웃 후보 = t1max < d0 − 5거래일 인 과거 주간 표본일(최소 min_hist 개).
    상태를 후보의 평균·표준편차로 표준화 → 유클리드 거리 가까운 k 개 날짜 → 특징별 상관 평균 w_f
    → 점수 = Σ w_f × (특징 순위 − 0.5). use_all=True 면 후보 전체 평균(국면 무시, 대조).
    weight: 'ic' 상관 평균 / 'sign' 부호만 / 'tstat' 평균÷표준편차.
    shuffle_seed: 날짜별 상태를 무작위로 섞음(위약). lag_state: 상태를 n 주 늦춤.
    decay: 이웃 대신 '최근일수록 큰 가중'(반감기 주 수, 대조)."""
    S = dtab[list(state)].copy()
    if lag_state:
        S = S.shift(lag_state)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        S = pd.DataFrame(S.values[rng.permutation(len(S))], index=S.index, columns=S.columns)
    ICm = dtab[[f"ic_{f}" for f in feats]].values
    dates = dtab.index
    t1v = dtab["t1max"].values
    ism = df["is_m"].values
    mdates = pd.DatetimeIndex(np.unique(df.loc[ism, "d"].values))
    mdates = mdates[mdates >= start]
    W = {}
    for d0 in mdates:
        kk = cidx.searchsorted(d0)
        cut = cidx[max(kk - 5, 0)]
        cand = np.where((t1v < np.datetime64(cut)) & (dates.values < np.datetime64(d0)))[0]
        cand = cand[np.isfinite(S.values[cand]).all(axis=1) & np.isfinite(ICm[cand]).all(axis=1)]
        if len(cand) < min_hist or not np.isfinite(S.loc[d0].values).all():
            continue
        if use_all:
            nb = cand
            wts = np.ones(len(nb))
        elif decay is not None:
            nb = cand
            age = np.arange(len(nb))[::-1]
            wts = 0.5 ** (age / decay)
        else:
            Sc = S.values[cand]
            mu, sd = Sc.mean(axis=0), Sc.std(axis=0)
            z = (Sc - mu) / sd
            z0 = (S.loc[d0].values - mu) / sd
            dist = np.sqrt(((z - z0) ** 2).sum(axis=1))
            nb = cand[np.argsort(dist)[:k]]
            wts = np.ones(len(nb))
        icn = ICm[nb]
        mu_ic = (icn * wts[:, None]).sum(axis=0) / wts.sum()
        if weight == "sign":
            w = np.sign(mu_ic)
        elif weight == "tstat":
            w = mu_ic / (icn.std(axis=0) + 1e-9)
        else:
            w = mu_ic
        W[d0] = w
    Wd = pd.DataFrame.from_dict(W, orient="index", columns=feats)
    mm = df[ism & df["d"].isin(Wd.index).values]
    Xf = mm[feats].fillna(0.5).values - 0.5
    wv = Wd.reindex(mm["d"]).values
    pred = np.full(len(df), np.nan)
    pred[np.where(ism & df["d"].isin(Wd.index).values)[0]] = (Xf * wv).sum(axis=1)
    out = _out(df, pred)
    return out, Wd


def year_ic_weights(dtab, feats, cidx, years=range(2005, 2027), top=None):
    """해마다 그해 시작 5거래일 전까지 레이블이 끝난 날짜의 특징별 평균 상관(|값|). top=n 이면 상위 n 개만 1, 나머지 0
    아니면 |평균 상관| / 최댓값 (축 가중). 미래정보 없음(그해 이전 자료만)"""
    out = {}
    for y in years:
        k = cidx.searchsorted(pd.Timestamp(f"{y}-01-01"))
        cut = cidx[max(k - 5, 0)]
        m = dtab["t1max"].values < np.datetime64(cut)
        a = dtab.loc[m, [f"ic_{f}" for f in feats]].mean().abs().values
        if top is not None:
            w = np.zeros(len(feats))
            w[np.argsort(-a)[:top]] = 1.0
        else:
            w = a / a.max()
        out[y] = w
    return out


def rank_avg(prs):
    """여러 예측을 날짜별 순위로 바꿔 평균(월말 행만)"""
    base = prs[0][["d", "code", "ret", "rk", "t1"]].copy()
    vals = []
    for x in prs:
        x = x.set_index(["d", "code"])["p"].reindex(pd.MultiIndex.from_frame(base[["d", "code"]]))
        vals.append(x.groupby(level=0).rank(pct=True).values)
    v = np.vstack(vals)
    base["p"] = np.where(np.isfinite(v).all(axis=0), v.mean(axis=0), np.nan)
    return base


def lgb_pred(name, tags):
    """1-4 LightGBM 예측(시드 평균) 불러오기. tags: 파일 이름 목록(work/ 기준) → p 평균"""
    out = None
    for i, t in enumerate(tags):
        x = pd.read_pickle(TRW / f"{t}.pkl")[["d", "code", "ret", "rk", "t1", "p"]].rename(columns={"p": f"p{i}"})
        out = x if out is None else out.merge(x[["d", "code", f"p{i}"]], on=["d", "code"], how="inner")
    # 1-4 와 같게: 시드별 예측을 날짜별 순위(0~1)로 바꾼 뒤 평균
    out["p"] = np.mean([out.groupby("d")[f"p{i}"].rank(pct=True).values for i in range(len(tags))], axis=0)
    return out[["d", "code", "ret", "rk", "t1", "p"]]


LGB_ALL = {"KR": ["pred1_KR_reg_all", "pred2_KR_reg_all_s1", "pred2_KR_reg_all_s2"],
           "US": ["pred1_US_reg_all", "pred2_US_reg_all_s1", "pred2_US_reg_all_s2"]}
LGB_MKT = {"KR": ["pred2_KR_reg_mkt", "pred3_KR_reg_mkt_s1", "pred3_KR_reg_mkt_s2"],
           "US": ["pred2_US_reg_mkt", "pred3_US_reg_mkt_s1", "pred3_US_reg_mkt_s2"]}


def lowvol_pred(df):
    out = _out(df, np.where(df["is_m"].values & (df["d"] >= "2005-01-01").values, 1 - df["vol60"].values, np.nan))
    return out


def run_strats(mk, preds, ew, rows, tagp="", buffers=(None, 0.3), cost2=True, log=p):
    for tag, pr in preds.items():
        for bf in buffers:
            t = tag + ("" if bf is None else " +버퍼")
            met, res, W, WS = T.strat(mk, pr, ew, tagp + t, buffer=bf)
            if cost2:
                met2, _, _, _ = T.strat(mk, pr, ew, t, buffer=bf, cost_mult=2.0)
                met["비용 2배 연"] = met2["연수익(CAGR)"]
            rows.append(met)
            log(f"{mk['name']} {t:22s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
                f"EW대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} "
                f"뒤t {met['뒤 동일가중 대비 t']:.2f} 회전 {met['연 회전율(편도)']:.1f} 거래 {met.get('거래 수', np.nan)} "
                f"비용2배 {met.get('비용 2배 연', np.nan):.1%} 롱숏 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) "
                f"IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    return rows
