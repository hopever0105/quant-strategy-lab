# -*- coding: utf-8 -*-
"""MLP판 MLP 횡단면 예측 — 공통 코드

모델: 행(종목·월) 단위 다층 퍼셉트론. 입력 = 종목 특징 P개(월말 횡단면 백분위 → −1~1) [+ 시장 특징 3개],
은닉 32 → 16(ReLU) → 1, 손실 = 평균제곱오차, 가중치 감쇠 1e-4(Adam), 묶음 4,096행, 최대 100회, 검증 10회 개선 없으면 멈춤.
walk-forward 2005~2026: 해마다 확장 창으로 다시 학습(cond_autoencoder/ca_lib.split_months 그대로 — 학습 월의 마지막 t1 이
검증 해 시작 − 5거래일 전, 마지막 36개월은 조기 종료 검증, 그 사이 1개월 띄움). 시드 0·1·2 예측 평균.

재사용: cond_autoencoder/ca_lib.py(month_frame·pack·split_months·tree_pred·tree_mkt_avg·restrict),
        ml_tree_rank/tr_lib.py(base_frame·feats_for·strat·month_ic·MKTF)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "autoencoder_trio/cond_autoencoder"))
sys.path.insert(0, str(STRAT / "ml_tree_rank"))
import ca_lib as CA   # noqa: E402
import tr_lib as T    # noqa: E402

M, E, CB, L, D = T.M, T.E, T.CB, T.L, T.D
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
CAW = STRAT / "autoencoder_trio/cond_autoencoder" / "work"

month_frame = CA.month_frame
pack = CA.pack
split_months = CA.split_months
tree_pred = CA.tree_pred
tree_mkt_avg = CA.tree_mkt_avg
restrict = CA.restrict


def p(s):
    print(s, flush=True)


def make_mlp(P, hidden=(32, 16), seed=0, dropout=0.0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    layers, a = [], P
    for h in hidden:
        layers += [nn.Linear(a, h), nn.ReLU()]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        a = h
    layers += [nn.Linear(a, 1)]
    return nn.Sequential(*layers)


def fit_mlp(Xtr, ytr, Xva, yva, hidden=(32, 16), seed=0, wd=1e-4, lr=1e-3, batch=4096, epochs=100, patience=10, dropout=0.0):
    """행 단위 학습. 반환: 검증 손실이 가장 낮았던 시점의 모델, 회수, 검증 MSE"""
    import torch
    torch.set_num_threads(8)
    model = make_mlp(Xtr.shape[1], hidden, seed, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, batch):
            ix = perm[s:s + batch]
            opt.zero_grad()
            loss = ((model(Xt[ix]).squeeze(-1) - yt[ix]) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(((model(Xv).squeeze(-1) - yv) ** 2).mean())
        if v < best - 1e-8:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, ep + 1, best


def wf_mlp(mk, feats, hidden=(32, 16), seeds=(0, 1, 2), years=range(2005, 2027), tag="", cache=True, mkt=False,
           mkt_shuffle=False, mkt_lag=0, target="y", wd=1e-4, dropout=0.0, epochs=100, patience=10, feat_shuffle=False):
    """walk-forward MLP.
    mkt: 시장 특징 3개(원값, 학습 월 평균·표준편차로 표준화, ±4 자름)를 입력에 추가.
    mkt_shuffle: 위약(월별 시장 특징 묶음을 무작위로 섞음) / mkt_lag: 시장 특징을 n개월 늦춤.
    target: 'y'(원 수익) / 'yd'(그달 횡단면 평균을 뺀 수익).
    feat_shuffle: 위약(학습 표본에서만 목표를 월 안에서 섞음 → 배울 것이 없어야 함).
    반환: pr(d, code, ret, rk, t1, p), 진단 DataFrame"""
    import torch
    name = mk["name"]
    fn = WORK / f"pred_{name}_{tag}.pkl"
    fd = WORK / f"diag_{name}_{tag}.pkl"
    if cache and fn.exists():
        return pd.read_pickle(fn), pd.read_pickle(fd)
    mf = month_frame(mk, feats)
    if target == "yd":
        mf["y"] = mf["y"] - mf.groupby("d")["y"].transform("mean")
    pk = pack(mf, feats)                      # split_months 용(월 위치)
    dates = pk["dates"]
    mpos = pd.Series(np.arange(len(dates)), index=dates)
    rowm = mpos.reindex(mf["d"].values).values  # 행 → 월 위치
    Xall = mf[feats].values.astype("float32")
    yall = mf["y"].values.astype("float32")
    if feat_shuffle:
        rng0 = np.random.default_rng(321)
        ysh = yall.copy()
        for _, ix in mf.groupby("d").indices.items():
            ysh[ix] = yall[rng0.permutation(ix)]
    if mkt:
        Q = mf.groupby("d")[T.MKTF].first().reindex(dates).values.astype("float32")
        if mkt_lag:
            Q = np.vstack([np.repeat(Q[:1], mkt_lag, 0), Q[:-mkt_lag]])
        if mkt_shuffle:
            Q = Q[np.random.default_rng(123).permutation(len(dates))]
        Q = np.nan_to_num(Q, nan=0.0)
    cidx = mk["C"].index
    pred = np.full(len(mf), np.nan)
    diag = []
    for y in years:
        tr, va, ok, te = split_months(pk, mf, cidx, y)
        if len(te) == 0 or len(tr) < 24:
            continue
        if mkt:
            mu, sd = Q[ok].mean(0), Q[ok].std(0) + 1e-8
            Qs = ((Q - mu) / sd).clip(-4, 4).astype("float32")
            X = np.hstack([Xall, Qs[rowm]]).astype("float32")
        else:
            X = Xall
        itr = np.isin(rowm, tr)
        iva = np.isin(rowm, va)
        ite = np.isin(rowm, te)
        ytr_use = ysh if feat_shuffle else yall
        P_te = np.zeros(ite.sum())
        for s in seeds:
            t1 = time.time()
            model, ep, vbest = fit_mlp(X[itr], ytr_use[itr], X[iva], yall[iva], hidden=hidden, seed=s, wd=wd,
                                       epochs=epochs, patience=patience, dropout=dropout)
            with torch.no_grad():
                P_te += model(torch.from_numpy(np.ascontiguousarray(X[ite]))).squeeze(-1).numpy() / len(seeds)
            diag.append({"시장": name, "설정": tag, "해": y, "시드": s, "학습 행": int(itr.sum()), "회": ep,
                         "검증 MSE": vbest, "초": round(time.time() - t1, 1)})
        yte = yall[ite]
        r2 = 1 - ((yte - P_te) ** 2).sum() / (yte ** 2).sum()
        diag.append({"시장": name, "설정": tag, "해": y, "시드": "평균", "예측 R2": r2})
        pred[ite] = P_te
        p(f"  {name} {tag} {y}: 학습 {len(tr)}개월 {int(itr.sum()):,}행, 예측 R² {r2:+.4f}")
    pr = mf[["d", "code", "ret", "rk", "t1"]].copy()
    pr["p"] = pred
    dg = pd.DataFrame(diag)
    pr.to_pickle(fn)
    dg.to_pickle(fd)
    return pr, dg


def ca_pred(name, tag):
    """조건부 오토인코더판 조건부 오토인코더 예측(같은 월말 표본)"""
    return pd.read_pickle(CAW / f"pred_{name}_{tag}.pkl")[["d", "code", "ret", "rk", "t1", "p"]]
