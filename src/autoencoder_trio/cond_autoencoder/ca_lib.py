# -*- coding: utf-8 -*-
"""1-15 조건부 오토인코더 팩터 — 공통 코드

모델(Gu·Kelly·Xiu 2021 '조건부 오토인코더' 틀)
- 노출 망 β(z): 종목 특징 z_{i,t}(P개) → 은닉층(ReLU) → K 개 요인 노출
- 요인 망 f: 관리 포트폴리오 x_t = (Z'Z + εI)^-1 Z' r_{t+1}(특징으로 만든 P+1 개 포트폴리오 수익) → 선형 → K 개 요인 수익
- 복원 r̂_{i,t+1} = β(z_{i,t}) · f_{t+1}, 손실 = 평균제곱오차 + L1
- 표본 밖 기대수익(순위에 씀) = β(z_{i,t}) · λ, λ = 학습 기간 요인 수익 평균(또는 최근 12개월 평균)

재사용
- ml_tree_rank/tr_lib.py : base_frame(주간 표본 × 특징 + 다음 21일 수익·t1), feats_for, strat(월 리밸런싱 상위 10%·롱숏·IC), month_ic
- ml_cv_label/cv_bt.py : month_points·weights_from(버퍼)·ew_ret·evaluate·factors·freg
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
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


# ---------------------------------------------------------------- 표본
def month_frame(mk, feats):
    """base_frame 의 월 마지막 주간 표본일만. 특징은 날짜별 다시 순위 → (순위 − 0.5) × 2, 결측 0.
    목표 y = 다음 21일 수익(월별 1%/99% 극단값 자름)"""
    df = T.base_frame(mk)
    df = df.copy()
    df["m"] = df["d"].dt.to_period("M")
    last = df.groupby("m")["d"].transform("max")
    mm = df[df["d"] == last].reset_index(drop=True)
    Z = mm.groupby("d")[feats].rank(pct=True)
    Z = ((Z - 0.5) * 2).fillna(0.0)
    out = mm[["d", "code", "ret", "rk", "t1"]].copy()
    lo = mm.groupby("d")["ret"].transform(lambda s: s.quantile(0.01))
    hi = mm.groupby("d")["ret"].transform(lambda s: s.quantile(0.99))
    out["y"] = mm["ret"].clip(lo, hi)
    for f in feats:
        out[f] = Z[f].values.astype("float32")
    for f in T.MKTF:                                   # 시장 특징 원값(종목 공통) — 노출 망 입력용, 학습 기간 평균·표준편차로 표준화
        out[f] = mm[f].values.astype("float32")
    return out


def mkt_matrix(mf, dates):
    """월 × 시장 특징 3개(원값)"""
    return mf.groupby("d")[T.MKTF].first().reindex(dates).values.astype("float32")


def pack(mf, feats):
    """월별로 묶은 텐서용 배열: Zp (T×N×P), Y (T×N), Mk (T×N 마스크), 날짜, 행 위치"""
    dates = np.sort(mf["d"].unique())
    g = mf.groupby("d").indices
    nmax = max(len(v) for v in g.values())
    P = len(feats)
    Tn = len(dates)
    Zp = np.zeros((Tn, nmax, P), dtype="float32")
    Y = np.zeros((Tn, nmax), dtype="float32")
    Mk = np.zeros((Tn, nmax), dtype=bool)
    rows = np.full((Tn, nmax), -1, dtype=np.int64)
    Zall = mf[feats].values.astype("float32")
    yall = mf["y"].values.astype("float32")
    for i, d in enumerate(dates):
        ix = g[d]
        n = len(ix)
        Zp[i, :n] = Zall[ix]
        Y[i, :n] = yall[ix]
        Mk[i, :n] = True
        rows[i, :n] = ix
    return dict(Z=Zp, Y=Y, M=Mk, dates=pd.DatetimeIndex(dates), rows=rows)


def managed(pk, ridge=1e-3):
    """관리 포트폴리오 x_t = (Z̃'Z̃ + ridge·I)^-1 Z̃' r_{t+1}, Z̃ = [1, Z] (P+1)"""
    Tn, _, P = pk["Z"].shape
    X = np.zeros((Tn, P + 1), dtype="float32")
    for i in range(Tn):
        m = pk["M"][i]
        Zt = np.hstack([np.ones((m.sum(), 1), dtype="float64"), pk["Z"][i, m].astype("float64")])
        A = Zt.T @ Zt / len(Zt) + ridge * np.eye(P + 1)
        X[i] = np.linalg.solve(A, Zt.T @ pk["Y"][i, m].astype("float64") / len(Zt))
    return X


# ---------------------------------------------------------------- 모델
def make_model(Pb, Px, K, hidden=(32,), seed=0, beta_linear=False):
    """Pb: 노출 망 입력 수(종목 특징 [+ 시장 특징]), Px: 관리 포트폴리오 수(종목 특징 + 절편)"""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class CA(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            a = Pb
            if not beta_linear:
                for h in hidden:
                    layers += [nn.Linear(a, h), nn.ReLU()]
                    a = h
            layers += [nn.Linear(a, K)]
            self.beta = nn.Sequential(*layers)
            self.fac = nn.Linear(Px, K)

        def forward(self, Z, X):
            b = self.beta(Z)                       # T×N×K
            f = self.fac(X)                        # T×K
            return (b * f[:, None, :]).sum(-1), b, f

    return CA()


def fit_one(Zb, Y, Mk, X, tr_m, va_m, K=5, hidden=(32,), seed=0, l1=1e-5, lr=1e-3, epochs=200, patience=15, batch=12,
            beta_linear=False):
    """Zb: 노출 망 입력(T×N×Pb), Y·Mk: 목표·마스크(T×N), X: 관리 포트폴리오(T×Px). tr_m, va_m: 월 위치.
    반환: 가장 좋은 검증 손실 시점의 모델"""
    import torch
    torch.set_num_threads(8)
    model = make_model(Zb.shape[2], X.shape[1], K, hidden, seed, beta_linear)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Zt = torch.from_numpy(Zb)
    Yt = torch.from_numpy(Y)
    Mt = torch.from_numpy(Mk.astype("float32"))
    Xt = torch.from_numpy(X)
    rng = np.random.default_rng(seed)

    def loss_on(ix, train):
        ix_t = torch.from_numpy(ix)
        pred, _, _ = model(Zt[ix_t], Xt[ix_t])
        m = Mt[ix_t]
        mse = (((pred - Yt[ix_t]) ** 2) * m).sum() / m.sum()
        if train:
            reg = sum(w.abs().sum() for n, w in model.named_parameters() if "weight" in n)
            return mse + l1 * reg
        return mse

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_m)
        for s in range(0, len(perm), batch):
            opt.zero_grad()
            ls = loss_on(perm[s:s + batch], True)
            ls.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_on(va_m, False))
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, ep + 1, best


def split_months(pk, mf, cidx, y, window=None, val_months=36):
    """해 y 검증: 학습 월 = 모든 표본의 t1 < y 첫 거래일 − 5거래일. 마지막 val_months 개월은 조기 종료 검증용,
    그 직전 1개월은 띄움(검증 첫 달과 21일 수익 겹침 방지)"""
    t0 = pd.Timestamp(f"{y}-01-01")
    k = cidx.searchsorted(t0)
    cut = cidx[max(k - 5, 0)]
    t1max = mf.groupby("d")["t1"].max().reindex(pk["dates"])
    ok = np.where((t1max.values < np.datetime64(cut)) & (pk["dates"] >= pd.Timestamp("2001-01-01")))[0]
    if window is not None:
        ok = ok[pk["dates"][ok] >= pd.Timestamp(f"{y - window}-01-01")]
    te = np.where(pk["dates"].year == y)[0]
    nv = min(val_months, len(ok) // 3)            # 초기 해(2005·2006)는 학습 월이 적어 검증을 3분의 1로 줄임
    va = ok[-nv:]
    tr = ok[: -(nv + 1)]
    return tr, va, ok, te


def wf_ca(mk, feats, K=5, hidden=(32,), seeds=(0, 1, 2), years=range(2005, 2027), lam="mean", window=None, tag="",
          beta_linear=False, l1=1e-5, cache=True, mkt=False, mkt_shuffle=False, mkt_lag=0, target="y", epochs=200, patience=15):
    """walk-forward 조건부 오토인코더.
    mkt: 시장 특징 3개(지수/200일선, 지수 60일 변동성, 지수 21일 수익)를 노출 망 입력에만 추가(학습 월 평균·표준편차로 표준화).
         관리 포트폴리오는 종목 특징만(시장 특징은 종목 공통이라 절편과 겹침).
    mkt_shuffle: 위약(월별 시장 특징 묶음을 무작위로 섞음), mkt_lag: 시장 특징을 몇 개월 늦춰 씀.
    target: 'y'(원 수익) / 'yd'(그달 횡단면 평균을 뺀 수익).
    반환: pr(d, code, ret, rk, t1, p[λ 학습 평균], p12[λ 최근 12개월]), 진단 DataFrame"""
    import torch
    name = mk["name"]
    fn = WORK / f"pred_{name}_{tag}.pkl"
    fd = WORK / f"diag_{name}_{tag}.pkl"
    if cache and fn.exists():
        return pd.read_pickle(fn), pd.read_pickle(fd)
    mf = month_frame(mk, feats)
    if target == "yd":
        mf["y"] = mf["y"] - mf.groupby("d")["y"].transform("mean")
    pk = pack(mf, feats)
    X = managed(pk)
    Tn, N, P = pk["Z"].shape
    if mkt:
        Q = mkt_matrix(mf, pk["dates"])
        if mkt_lag:
            Q = np.vstack([np.repeat(Q[:1], mkt_lag, 0), Q[:-mkt_lag]])
        if mkt_shuffle:
            Q = Q[np.random.default_rng(123).permutation(Tn)]
        Q = np.nan_to_num(Q, nan=0.0)
    cidx = mk["C"].index
    pred = np.full(len(mf), np.nan)
    pred12 = np.full(len(mf), np.nan)
    diag = []
    for y in years:
        tr, va, ok, te = split_months(pk, mf, cidx, y, window=window)
        if len(te) == 0 or len(tr) < 24:
            continue
        if mkt:
            mu, sd = Q[ok].mean(0), Q[ok].std(0) + 1e-8
            Qs = ((Q - mu) / sd).clip(-4, 4).astype("float32")
            Zb = np.concatenate([pk["Z"], np.broadcast_to(Qs[:, None, :], (Tn, N, 3))], axis=2).astype("float32")
        else:
            Zb = pk["Z"]
        P_all = np.zeros((len(te), N))
        P12 = np.zeros_like(P_all)
        Rt_all = np.zeros_like(P_all)
        for s in seeds:
            t1 = time.time()
            model, ep, vbest = fit_one(Zb, pk["Y"], pk["M"], X, tr, va, K=K, hidden=hidden, seed=s, beta_linear=beta_linear, l1=l1,
                                       epochs=epochs, patience=patience)
            with torch.no_grad():
                Zt = torch.from_numpy(np.ascontiguousarray(Zb[te]))
                Xt = torch.from_numpy(X)
                f_ok = model.fac(Xt[torch.from_numpy(ok)]).numpy()               # 학습 기간(검증 포함) 요인 수익
                b_te = model.beta(Zt).numpy()                                        # 검증 해 노출
                f_te = model.fac(Xt[torch.from_numpy(te)]).numpy()                # 진단용(사후) 요인 수익
            lam_m = f_ok.mean(0)
            lam_12 = f_ok[-12:].mean(0)
            P_all += b_te @ (lam_m if lam == "mean" else lam_12) / len(seeds)
            P12 += b_te @ lam_12 / len(seeds)
            Rt_all += (b_te * f_te[:, None, :]).sum(-1) / len(seeds)
            diag.append({"시장": name, "설정": tag, "해": y, "시드": s, "학습 월": len(tr), "회": ep, "검증 MSE": vbest,
                         "초": round(time.time() - t1, 1), **{f"λ{k + 1}": v for k, v in enumerate(lam_m)}})
        msk = pk["M"][te]
        Yte = pk["Y"][te]
        sse_tot = ((Yte - Rt_all) ** 2)[msk].sum()
        sse_pred = ((Yte - P_all) ** 2)[msk].sum()
        ss = (Yte ** 2)[msk].sum()
        diag.append({"시장": name, "설정": tag, "해": y, "시드": "평균", "전체 R2": 1 - sse_tot / ss, "예측 R2": 1 - sse_pred / ss})
        rr = pk["rows"][te][msk]
        pred[rr] = P_all[msk]
        pred12[rr] = P12[msk]
        p(f"  {name} {tag} {y}: 학습 {len(tr)}개월, 전체 R² {1 - sse_tot / ss:.3f}, 예측 R² {1 - sse_pred / ss:+.4f}")
    pr = mf[["d", "code", "ret", "rk", "t1"]].copy()
    pr["p"] = pred
    pr["p12"] = pred12
    dg = pd.DataFrame(diag)
    pr.to_pickle(fn)
    dg.to_pickle(fd)
    return pr, dg


def tree_pred(name, tag="reg_all"):
    """1-4 LightGBM 예측(같은 주간 표본) — 비교용"""
    return pd.read_pickle(TRW / f"pred1_{name}_{tag}.pkl")


def tree_mkt_avg(name):
    """1-4 최종 후보(시장 특징, 시드 0·1·2 평균)"""
    fs = [TRW / f"pred2_{name}_reg_mkt.pkl", TRW / f"pred3_{name}_reg_mkt_s1.pkl", TRW / f"pred3_{name}_reg_mkt_s2.pkl"]
    out = None
    for i, f in enumerate(fs):
        x = pd.read_pickle(f)[["d", "code", "ret", "rk", "t1", "p"]].rename(columns={"p": f"p{i}"})
        out = x if out is None else out.merge(x[["d", "code", f"p{i}"]], on=["d", "code"], how="inner")
    out["p"] = out[["p0", "p1", "p2"]].mean(axis=1)
    return out[["d", "code", "ret", "rk", "t1", "p"]]


def restrict(pr, ref):
    """pr 을 ref 의 (d, code) 월말 표본으로 맞춤(같은 표본에서 비교)"""
    k = ref[ref["p"].notna()][["d", "code"]]
    return pr.merge(k, on=["d", "code"], how="inner")
