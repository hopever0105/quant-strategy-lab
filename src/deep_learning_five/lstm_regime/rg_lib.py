# -*- coding: utf-8 -*-
"""LSTM 시장 국면 — 지수 하나(코스피·SPY)의 60일 흐름 → 다음 21일 초과수익 > 0 확률 → 비중
재사용: dl_candle_cnn/cc_lib.market(bench = 지수 일간 수익, rf = 일간 무위험), 엔진 E.backtest·E.metrics. KRX 요청 없음.
특징(하루마다 7개, d 종가까지): 일간 수익×20, 20일 변동성(연율)÷0.3, 지수/200일선−1 ×3, 지수/50일선−1 ×5, 252일 고점 대비 낙폭×2, 20일 수익×5, 60일 변동성(연율)÷0.3
목표: d+1 종가 → d+22 종가 지수 수익 − 같은 기간 무위험 > 0
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/dl_candle_cnn"))
import cc_lib as C  # noqa: E402

E = C.E
p = C.p
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
T = 60
FEAT = ["일간 수익", "20일 변동성", "200일선 이격", "50일선 이격", "252일 고점 대비 낙폭", "20일 수익", "60일 변동성"]
COST = 0.0005          # 지수 ETF 편도 0.05%(1-23 cnn_crash_heatmap 과 같은 가정)


def frame(name):
    mk = C.market(name)
    r = mk["bench"].astype("float64").fillna(0.0)
    rf = mk["rf"].reindex(r.index).fillna(0.0)
    P = (1 + r).cumprod()
    f = pd.DataFrame(index=r.index)
    f["r"] = (r * 20).clip(-3, 3)
    f["v20"] = r.rolling(20).std() * np.sqrt(252) / 0.3
    f["d200"] = (P / P.rolling(200).mean() - 1) * 3
    f["d50"] = (P / P.rolling(50).mean() - 1) * 5
    f["dd"] = (P / P.rolling(252, min_periods=60).max() - 1) * 2
    f["r20"] = (P / P.shift(20) - 1) * 5
    f["v60"] = r.rolling(60).std() * np.sqrt(252) / 0.3
    # 목표: 행 i 의 d+1 종가 → d+22 종가 (일간 수익 i+2 … i+22)
    lr = np.log1p(r)
    lrf = np.log1p(rf)
    fwd = np.expm1(lr.rolling(21).sum().shift(-22))
    fwdrf = np.expm1(lrf.rolling(21).sum().shift(-22))
    df = f.copy()
    df["fwd"] = fwd
    df["ex"] = fwd - fwdrf
    df["y"] = np.where(df["ex"].notna(), (df["ex"] > 0).astype(float), np.nan)
    df["t1"] = pd.Series(r.index, index=r.index).shift(-22)
    df["P"] = P
    df["ma200"] = P.rolling(200).mean()
    df["ma210d"] = P.rolling(210).mean()
    return mk, r, rf, df


def seq_array(df):
    X = df[["r", "v20", "d200", "d50", "dd", "r20", "v60"]].values.astype(np.float32)
    ok = np.isfinite(X).all(1)
    S = np.full((len(df), T, X.shape[1]), np.nan, dtype=np.float32)
    for i in range(T - 1, len(df)):
        S[i] = X[i - T + 1:i + 1]
    good = np.array([ok[max(0, i - T + 1):i + 1].all() and i >= T - 1 for i in range(len(df))])
    return S, good


def fit_lstm(S, y, tr, te, seed=0, hid=16, epochs=30, lr=1e-3, shuffle_time=False):
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = np.random.default_rng(7).permutation(T) if shuffle_time else None
    tr = np.asarray(tr)
    cut = int(len(tr) * 0.85)
    trn, val = tr[:cut], tr[cut:]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(S.shape[2], hid, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid, 2))

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(o[:, -1])
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    def xb(ix):
        x = S[ix]
        if perm is not None:
            x = x[:, perm]
        return torch.from_numpy(np.ascontiguousarray(x))

    def pred(ix):
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(xb(ix)), 1)[:, 1].numpy()
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        pm = rng.permutation(trn)
        for s in range(0, len(pm), 128):
            b = pm[s:s + 128]
            opt.zero_grad()
            loss = lossf(net(xb(b)), torch.from_numpy(y[b].astype(np.int64)))
            loss.backward()
            opt.step()
        pv = pred(val)
        vl = float(-np.mean(y[val] * np.log(pv + 1e-9) + (1 - y[val]) * np.log(1 - pv + 1e-9)))
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(state)
    return pred(np.asarray(te))


def fit_logit(df, tr, te, cols=("r", "v20", "d200", "d50", "dd", "r20", "v60")):
    from sklearn.linear_model import LogisticRegression
    X = df[list(cols)].values
    m = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], df["y"].values[tr].astype(int))
    return m.predict_proba(X[te])[:, 1], m


def walk(df, S, good, kind="lstm", seeds=(0, 1, 2, 3, 4), start=2005, **kw):
    """해마다 1월 1일 재학습(확장 창), 그해 하루하루 예측. 학습 = 목표 끝(t1) < 그해 첫 거래일 − 5거래일"""
    idx = df.index
    y = df["y"].values
    pred = pd.Series(np.nan, index=idx)
    coefs = {}
    for yr in range(start, idx[-1].year + 1):
        te = np.where((idx.year == yr) & good)[0]
        if len(te) == 0:
            continue
        lim = idx[max(idx.searchsorted(pd.Timestamp(f"{yr}-01-01")) - 5, 0)]
        tr = np.where(good & np.isfinite(y) & (df["t1"].values < np.datetime64(lim)))[0]
        if kind == "logit":
            pe, m = fit_logit(df, tr, te)
            coefs[yr] = m.coef_[0]
        else:
            pe = np.mean([fit_lstm(S, y, tr, te, seed=s, **kw) for s in seeds], 0)
        pred.iloc[te] = pe
    return pred, coefs


def weights_from(w, nd):
    """d 의 비중 → d+1 날짜(다음 날 진입). 바뀐 날만 엔진에 넘김"""
    W = {}
    last = None
    for d, v in w.dropna().items():
        if d not in nd:
            continue
        v = float(v)
        if last is None or abs(v - last) > 1e-9:
            W[nd[d]] = pd.Series([v], index=["IDX"])
            last = v
    return W


def run(mk, r, rf, w, tag, start, cost=COST):
    R2 = pd.DataFrame({"IDX": r})
    nd = C.next_day_map(mk)
    W = weights_from(w[w.index >= start], nd)
    res = E.backtest(R2, rf, W, cost=cost, end=r.index[-1])
    ret = res["ret"][res["ret"].index >= min(W)]
    met = E.metrics(ret, rf, bench=mk["bench"], turn=res["turn"], trades=res["trades"], name=tag)
    return met, ret, res
