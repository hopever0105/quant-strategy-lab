# -*- coding: utf-8 -*-
"""LSTM 종목 순위 — 공용 코드: 60일 하루 자료 순서열 → LSTM → walk-forward

재사용(KRX 요청 없음)
- dl_indicator_grid/ig_lib(→ dl_candle_cnn/cc_lib·eval_common): market·주간 표본 meta·wf_blocks·evaluate·지표 격자(grids, 비교·회귀용)
- 1-9 의 예측(work/pred_*)은 IG_WORK 에서 읽어 비교에 씀

순서열: d−59 … d 의 하루 값 7개 (N × 60 × 7, float16)
  0 그날 수익률의 유니버스 안 백분위 − 0.5      1 수익률 원값(±30% 자름) × 5
  2 거래대금 ÷ 종목 자신의 직전 60일 평균, 로그(±3 자름) ÷ 3   3 그날 거래대금의 유니버스 안 백분위 − 0.5
  4 하루 범위 (고가−저가)/종가 의 유니버스 안 백분위 − 0.5      5 종가 위치 (종가−저가)/(고가−저가) − 0.5
  6 거래한 날 1 / 안 한 날 0  (안 한 날의 0~5 는 0)
목표: y21(1-8 meta 그대로), purge t1_21
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/dl_indicator_grid"))
import ig_lib as IG  # noqa: E402

C, EC, CB, E, M = IG.C, IG.EC, IG.CB, IG.E, IG.M
p = IG.p
IND, IND_KO, NDAY, grids = IG.IND, IG.IND_KO, IG.NDAY, IG.grids
IG_WORK = IG.WORK
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
C.OUT = OUT                         # eval_common.run 결과를 이 폴더에
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
T = 60
NF = 7
FEAT_KO = ["수익률 백분위", "수익률 원값", "거래대금 ÷ 자기 60일 평균(로그)", "거래대금 백분위", "하루 범위 백분위", "종가 위치(하루 안)", "거래 여부"]


def day_panels(mk, name):
    """하루 값 패널 7개(float16). 캐시 work/day_<시장>.npz"""
    fn = WORK / f"day_{name}.npz"
    if fn.exists():
        z = np.load(fn)
        return [z[f"f{k}"] for k in range(NF)]
    Cc = mk["C"].astype("float64")
    trade = Cc.notna()
    U = mk["U"].reindex(Cc.index).fillna(False).astype(bool)
    R = mk["R"].astype("float64").where(trade)
    H = mk["H"].astype("float64").where(trade)
    Lw = mk["L"].astype("float64").where(trade)
    A = mk["AMT"].astype("float64").where(trade & (mk["AMT"] > 0))

    def prk(x):
        return (x.where(U).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True) - 0.5)
    f = [None] * NF
    f[0] = prk(R)
    f[1] = R.clip(-0.3, 0.3) * 5
    a60 = A.shift(1).rolling(60, min_periods=20).mean()
    f[2] = (np.log(A / a60)).clip(-3, 3) / 3
    f[3] = prk(np.log(A))
    rng = (H - Lw) / Cc
    f[4] = prk(rng)
    f[5] = ((Cc - Lw) / (H - Lw)).where(H > Lw) - 0.5
    f[6] = trade.astype(float)
    out = []
    for k in range(NF):
        v = f[k].where(trade).values if k < 6 else f[k].values
        v = np.where(np.isfinite(v), v, 0.0).astype("float16")
        out.append(v)
    np.savez(fn, **{f"f{k}": out[k] for k in range(NF)})
    return out


def seqs(mk, meta, name):
    """meta 의 (d, code) 마다 60 × 7 순서열. 캐시 work/S_<시장>.npy"""
    fn = WORK / f"S_{name}.npy"
    if fn.exists():
        return np.load(fn, mmap_mode="r")
    dp = day_panels(mk, name)
    idx = mk["C"].index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    colpos = pd.Series(np.arange(mk["C"].shape[1]), index=mk["C"].columns)
    di = pos.reindex(meta["d"].values).values.astype(int)
    ci = colpos.reindex(meta["code"].values).values.astype(int)
    S = np.lib.format.open_memmap(fn, mode="w+", dtype="float16", shape=(len(meta), T, NF))
    rows = di[:, None] + np.arange(-T + 1, 1)[None, :]
    rows = np.clip(rows, 0, None)
    for s in range(0, len(meta), 100_000):
        sl = slice(s, s + 100_000)
        for k in range(NF):
            S[sl, :, k] = dp[k][rows[sl], ci[sl, None]]
    S.flush()
    del S
    return np.load(fn, mmap_mode="r")


# ---------------------------------------------------------------- 모델


def make_lstm(hid=32, layers=1, drop=0.2, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(NF, hid, num_layers=layers, batch_first=True, dropout=(drop if layers > 1 else 0.0))
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hid, 2))

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(o[:, -1])
    return Net()


def fit_predict(S, meta, tr, te, ycol="y21", seed=0, epochs=5, max_train=150_000, batch=1024, lr=1e-3, hid=32,
                shuffle_time=False, verbose=True):
    """학습 tr(시간순 마지막 15% 조기 종료 검증) → te 예측 확률. shuffle_time=True 면 표본마다 같은 고정 순서로 날짜를 섞음(위약)"""
    import os
    import torch
    import torch.nn as nn
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "3")))
    rng = np.random.default_rng(seed)
    perm = np.random.default_rng(7).permutation(T) if shuffle_time else None
    y = meta[ycol].values
    tr = np.asarray(tr)
    tr = tr[np.isfinite(y[tr])]
    tr = tr[np.argsort(meta["d"].values[tr], kind="stable")]
    cut = int(len(tr) * 0.85)
    trn, val = tr[:cut], tr[cut:]
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    if len(val) > 60_000:
        val = np.sort(rng.choice(val, 60_000, replace=False))
    net = make_lstm(hid=hid, seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()

    def xb_of(b):
        x = np.asarray(S[b], dtype=np.float32)
        if perm is not None:
            x = x[:, perm]
        return torch.from_numpy(x)

    def predict(ix):
        net.eval()
        ix = np.asarray(ix)
        order = np.argsort(ix, kind="stable")
        out = np.empty(len(ix))
        with torch.no_grad():
            for s in range(0, len(ix), 8192):
                b = ix[order[s:s + 8192]]
                out[order[s:s + 8192]] = torch.softmax(net(xb_of(b)), 1)[:, 1].numpy()
        return out

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        tl, nb = 0.0, 0
        pm = rng.permutation(trn)
        for s in range(0, len(pm), batch):
            b = np.sort(pm[s:s + batch])
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = lossf(net(xb_of(b)), torch.from_numpy(y[b].astype(np.int64)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += float(loss)
            nb += 1
        pv = predict(val)
        vl = float(-np.mean(y[val] * np.log(pv + 1e-9) + (1 - y[val]) * np.log(1 - pv + 1e-9)))
        if verbose:
            p(f"    에폭 {ep + 1}: 학습 손실 {tl / nb:.4f}, 검증 손실 {vl:.4f}, {time.time() - t0:.0f}초")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    return predict(np.asarray(te))


def logit_seq(S, meta, tr, te, ycol="y21"):
    """대조군: 순서열 요약값(채널마다 최근 5·20·60일 평균, 표준편차) 로지스틱"""
    from sklearn.linear_model import LogisticRegression
    y = meta[ycol].values

    def feats(ix):
        ix = np.asarray(ix)
        order = np.argsort(ix, kind="stable")
        out = np.empty((len(ix), NF * 4), dtype=np.float32)
        for s in range(0, len(ix), 50_000):
            b = ix[order[s:s + 50_000]]
            x = np.asarray(S[b], dtype=np.float32)
            f = np.concatenate([x[:, -5:].mean(1), x[:, -20:].mean(1), x.mean(1), x[:, -20:].std(1)], 1)
            out[order[s:s + 50_000]] = f
        return out
    tr = np.asarray(tr)
    tr = tr[np.isfinite(y[tr])]
    if len(tr) > 500_000:
        tr = np.sort(np.random.default_rng(0).choice(tr, 500_000, replace=False))
    m = LogisticRegression(C=1.0, max_iter=400)
    m.fit(feats(tr), y[tr].astype(int))
    return m.predict_proba(feats(te))[:, 1]


def run_wf(S, meta, mk, tag, name, kind="lstm", seeds=(0, 1), ycol="y21", t1col="t1_21", **kw):
    fn = WORK / f"pred_{tag}_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    pred = np.full(len(meta), np.nan)
    t0 = time.time()
    for tr, te, a in C.wf_blocks(meta, t1col=t1col, cidx=mk["C"].index):
        part = WORK / f"part_{tag}_{name}_{a}.npy"
        if part.exists():
            pred[te] = np.load(part)
            continue
        ps = []
        for s in seeds:
            t1 = time.time()
            if kind == "logitseq":
                ps.append(logit_seq(S, meta, tr, te, ycol=ycol))
            else:
                ps.append(fit_predict(S, meta, tr, te, ycol=ycol, seed=s, **kw))
            p(f"  [{tag}] {name} 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, 시드 {s}, {time.time() - t1:.0f}초")
            if kind == "logitseq":
                break
        pe = np.mean(ps, 0)
        np.save(part, pe)
        pred[te] = pe
    out = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
    out["p"] = pred
    out = out[out["p"].notna()].reset_index(drop=True)
    pd.to_pickle(out, fn)
    p(f"{name} {tag} 끝: 예측 {len(out):,}, {time.time() - t0:.0f}초")
    return out
