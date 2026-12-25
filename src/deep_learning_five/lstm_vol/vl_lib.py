# -*- coding: utf-8 -*-
"""LSTM 변동성 예측 — 공용 코드
재사용: lstm_rank/ls_lib(60일 순서열 S, market, 주간 표본 meta, wf_blocks, 평가 엔진). KRX 요청 없음.
목표: fvol = d+2 ~ d+22 일간 수익의 표준편차(= d+1 종가 진입 뒤 21거래일), frk = 그날 표본 안 fvol 백분위 − 0.5
예측기: LSTM 회귀(순서열 → frk, 평균제곱오차) / 과거 실현 변동성 5·20·60일 / HAR 식 선형(5·20·60일 변동성·20일 하루 범위 순위 → frk)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/lstm_rank"))
import ls_lib as LS  # noqa: E402

C, EC, CB, E = LS.C, LS.EC, LS.CB, LS.E
p = LS.p
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
C.OUT = OUT
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)


def targets(mk, meta, name):
    """표본마다 미래 21일 변동성·과거 변동성·하루 범위. 캐시 work/tgt_<시장>.pkl"""
    fn = WORK / f"tgt_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    Cc = mk["C"].astype("float64")
    trade = Cc.notna()
    R = mk["R"].astype("float64").where(trade)
    H = mk["H"].astype("float64").where(trade)
    Lw = mk["L"].astype("float64").where(trade)
    rng = ((H - Lw) / Cc).where(H >= Lw)
    hv = {k: R.rolling(k, min_periods=max(3, int(k * 0.75))).std() for k in (5, 20, 60)}
    rg20 = rng.rolling(20, min_periods=15).mean()
    fut = R.rolling(21, min_periods=15).std().shift(-22)        # 행 i 에 d+2 ~ d+22 표준편차
    idx = Cc.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    colpos = pd.Series(np.arange(Cc.shape[1]), index=Cc.columns)
    di = pos.reindex(meta["d"].values).values.astype(int)
    ci = colpos.reindex(meta["code"].values).values.astype(int)
    out = meta[["d", "code", "ret21", "y21", "t1_21"]].copy()
    out["fvol"] = fut.values[di, ci]
    for k in (5, 20, 60):
        out[f"hv{k}"] = hv[k].values[di, ci]
    out["rg20"] = rg20.values[di, ci]
    out["frk"] = out.groupby("d")["fvol"].rank(pct=True) - 0.5
    pd.to_pickle(out, fn)
    return out


def fit_reg(S, y, tr, te, seed=0, epochs=5, max_train=150_000, batch=1024, lr=1e-3, hid=32, d=None, verbose=True):
    import os
    import torch
    import torch.nn as nn
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "3")))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = np.asarray(tr)
    tr = tr[np.isfinite(y[tr])]
    tr = tr[np.argsort(d[tr], kind="stable")]
    cut = int(len(tr) * 0.85)
    trn, val = tr[:cut], tr[cut:]
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    if len(val) > 60_000:
        val = np.sort(rng.choice(val, 60_000, replace=False))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(LS.NF, hid, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hid, 1))

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(o[:, -1]).squeeze(1)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.MSELoss()

    def xb(b):
        return torch.from_numpy(np.asarray(S[b], dtype=np.float32))

    def predict(ix):
        net.eval()
        ix = np.asarray(ix)
        order = np.argsort(ix, kind="stable")
        out = np.empty(len(ix))
        with torch.no_grad():
            for s in range(0, len(ix), 8192):
                b = ix[order[s:s + 8192]]
                out[order[s:s + 8192]] = net(xb(b)).numpy()
        return out
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        pm = rng.permutation(trn)
        tl, nb = 0.0, 0
        for s in range(0, len(pm), batch):
            b = np.sort(pm[s:s + batch])
            opt.zero_grad()
            loss = lossf(net(xb(b)), torch.from_numpy(y[b].astype(np.float32)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += float(loss)
            nb += 1
        vl = float(np.mean((predict(val) - y[val]) ** 2))
        if verbose:
            p(f"    에폭 {ep + 1}: 학습 {tl / nb:.5f}, 검증 {vl:.5f}, {time.time() - t0:.0f}초")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    return predict(np.asarray(te))


def har_predict(tg, tr, te):
    """HAR 식 선형: 그날 백분위로 바꾼 5·20·60일 변동성·20일 하루 범위 → frk (학습 블록 전체 최소제곱)"""
    cols = ["hv5", "hv20", "hv60", "rg20"]
    Z = np.column_stack([tg.groupby("d")[c].rank(pct=True).fillna(0.5).values - 0.5 for c in cols])
    Z = np.c_[np.ones(len(tg)), Z]
    y = tg["frk"].values
    tr = np.asarray(tr)
    tr = tr[np.isfinite(y[tr])]
    b, *_ = np.linalg.lstsq(Z[tr], y[tr], rcond=None)
    return Z[np.asarray(te)] @ b, b


def run_wf(S, meta, tg, mk, tag, name, kind="lstm", seeds=(0, 1), **kw):
    fn = WORK / f"pred_{tag}_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    pred = np.full(len(meta), np.nan)
    y = tg["frk"].values
    d = meta["d"].values
    coefs = []
    t0 = time.time()
    for tr, te, a in C.wf_blocks(meta, t1col="t1_21", cidx=mk["C"].index):
        part = WORK / f"part_{tag}_{name}_{a}.npy"
        if part.exists():
            pred[te] = np.load(part)
            continue
        if kind == "har":
            pe, b = har_predict(tg, tr, te)
            coefs.append(pd.Series(b, index=["상수", "hv5", "hv20", "hv60", "rg20"], name=a))
        else:
            ps = []
            for s in seeds:
                t1 = time.time()
                ps.append(fit_reg(S, y, tr, te, seed=s, d=d, **kw))
                p(f"  [{tag}] {name} 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, 시드 {s}, {time.time() - t1:.0f}초")
            pe = np.mean(ps, 0)
        np.save(part, pe)
        pred[te] = pe
    out = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
    out["pv"] = pred                    # 예측 변동성 순위(클수록 변동성 큼)
    out = out[out["pv"].notna()].reset_index(drop=True)
    pd.to_pickle(out, fn)
    if coefs:
        pd.DataFrame(coefs).to_csv(OUT / f"coef_{tag}_{name}.csv", encoding="utf-8-sig")
    p(f"{name} {tag} 끝: {len(out):,}, {time.time() - t0:.0f}초")
    return out
