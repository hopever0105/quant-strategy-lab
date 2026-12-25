# -*- coding: utf-8 -*-
"""오토인코더 잔차 반전 (대기열 1-13) — 공용 코드

재사용(KRX 요청 없음)
- lstm_rank/ls_lib(→ dl_indicator_grid/ig_lib → dl_candle_cnn/cc_lib·eval_common): market·주간 표본 meta·wf_blocks·평가 엔진
- lstm_rank/work/S_<시장>.npy: 종목별 d−59 … d 60거래일 × 7 순서열(1-10 에서 d 까지 자른 자료로 재계산 불일치 0 확인)
  여기서는 채널 1(수익률 원값 ±30% 자름 × 5)과 채널 6(거래 여부)만 씀

경로 모양: z_t = r_t ÷ (그 60일 표준편차), c = z 의 누적합 − 평균(60개)  → 자기 변동성 단위의 '가격 경로 모양'(수준 없음)
모델: 오토인코더 60 → 32 → k → 32 → 60(tanh), 주성분분석 k 개(선형 대조). 블록 walk-forward(학습 = 블록 시작 − 5거래일 전에 목표가 끝난 표본)
점수(높을수록 매수):
  ae_res5  = −(잔차 e = c − ĉ 의 마지막 5일 평균)        pca_res5 = 같은 것을 주성분분석으로
  ae_err   = −(잔차 제곱 평균, 60일)                    dist5   = −(c 마지막 5일 평균)  (모델 없는 '경로 평균 대비 위치')
  rev5z    = −(z 마지막 5일 합)                         rev5    = −(r 마지막 5일 합)     rev21 = −(r 마지막 21일 합)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/lstm_rank"))
import ls_lib as LS  # noqa: E402

C, EC, CB, E, M = LS.C, LS.EC, LS.CB, LS.E, LS.M
p = LS.p
IG_WORK = LS.WORK                    # 1-10 예측(lstm 등)·순서열 위치
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
C.OUT = OUT                          # eval_common.run 결과를 이 폴더에
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
T = 60


def meta_of(name):
    return pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")


def paths(name):
    """(r, c) — r: N×60 수익률 원값, c: N×60 경로 모양. 캐시 work/path_<시장>.npz"""
    fn = WORK / f"path_{name}.npz"
    if fn.exists():
        z = np.load(fn)
        return z["r"], z["c"]
    S = np.load(LS.WORK / f"S_{name}.npy", mmap_mode="r")
    n = S.shape[0]
    r = np.empty((n, T), dtype=np.float32)
    c = np.empty((n, T), dtype=np.float32)
    for s in range(0, n, 100_000):
        blk = np.asarray(S[s:s + 100_000, :, [1, 6]], dtype=np.float32)
        rr = blk[:, :, 0] / 5.0
        tr = blk[:, :, 1] > 0
        rr = np.where(tr, rr, 0.0)
        sd = rr.std(1, keepdims=True)
        zz = rr / np.maximum(sd, 1e-3)
        cc = np.cumsum(zz, 1)
        cc = cc - cc.mean(1, keepdims=True)
        r[s:s + 100_000] = rr
        c[s:s + 100_000] = cc
    np.savez(fn, r=r, c=c)
    return r, c


def make_ae(k=4, hid=32, seed=0, nin=T):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(nin, hid), nn.Tanh(), nn.Linear(hid, k), nn.Linear(k, hid), nn.Tanh(), nn.Linear(hid, nin))


def fit_ae(X, tr, te, k=4, hid=32, seed=0, epochs=8, max_train=300_000, batch=2048, lr=1e-3):
    """X[tr] 로 복원 학습 → X[te] 복원값"""
    import torch
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "4")))
    rng = np.random.default_rng(seed)
    trn = np.asarray(tr)
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    Xt = torch.from_numpy(np.ascontiguousarray(X[trn]))
    net = make_ae(k=k, hid=hid, seed=seed, nin=X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(Xt)))
        tot = 0.0
        net.train()
        for i in range(0, len(Xt), batch):
            xb = Xt[perm[i:i + batch]]
            loss = ((net(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
    net.eval()
    out = np.empty((len(te), X.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(te), 50_000):
            out[i:i + 50_000] = net(torch.from_numpy(np.ascontiguousarray(X[te[i:i + 50_000]]))).numpy()
    return out, tot / len(Xt)


def fit_pca(X, tr, te, k=4, seed=0, max_train=300_000):
    rng = np.random.default_rng(seed)
    trn = np.asarray(tr)
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    A = X[trn].astype(np.float64)
    mu = A.mean(0)
    _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
    V = Vt[:k].T
    B = X[te].astype(np.float64) - mu
    rec = (B @ V) @ V.T + mu
    ev = (sv[:k] ** 2).sum() / (sv ** 2).sum()
    return rec.astype(np.float32), ev


def recon_wf(X, meta, name, tag, kind="ae", seeds=(0, 1), k=4, **kw):
    """블록 walk-forward 복원값(N×60, 시드 평균). 캐시 work/rec_<tag>_<시장>.npy, 블록별 part"""
    fn = WORK / f"rec_{tag}_{name}.npy"
    if fn.exists():
        return np.load(fn)
    mk = C.market(name)
    rec = np.full(X.shape, np.nan, dtype=np.float32)
    info = []
    for tr, te, a in C.wf_blocks(meta, t1col="t1_21", cidx=mk["C"].index):
        part = WORK / f"part_{tag}_{name}_{a}.npy"
        if part.exists():
            rec[te] = np.load(part)
            continue
        t0 = time.time()
        if kind == "pca":
            out, ev = fit_pca(X, tr, te, k=k)
            info.append(f"블록 {a} 설명력 {ev:.3f}")
        else:
            outs = []
            for s in seeds:
                o, l_ = fit_ae(X, tr, te, k=k, seed=s, **kw)
                outs.append(o)
                info.append(f"블록 {a} 시드 {s} 학습 손실 {l_:.4f}")
            out = np.mean(outs, 0)
        np.save(part, out)
        rec[te] = out
        p(f"  [{tag}] {name} 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, {time.time() - t0:.0f}초 | {info[-1]}")
    np.save(fn, rec)
    return rec


def pred_frame(meta, score):
    out = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
    out["p"] = score
    return out[out["p"].notna()].reset_index(drop=True)
