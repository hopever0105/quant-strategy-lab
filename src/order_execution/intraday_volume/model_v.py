# -*- coding: utf-8 -*-
"""S-004 시간대별 거래량 비율 예측 - 특징·모델·평가

목표: 내일(당일 아침 기준) 종목별 7개 구간 거래량 비율 [09,10,11,12,13,14시, 마감 동시호가]
모델: 기준(최근 N일 같은 구간 평균) / LightGBM / 1D-CNN(인코더 2개: 과거 비율 흐름 + 달력·시장)
평가: L1 오차 = Σ|예측 비율 − 실제 비율| (0~2, ×100 해서 %p), VWAP 차이(bp) = |예측 비율대로 나눠 산 평균가 ÷ 실제 VWAP − 1|
구간: 학습 적합 ~2024-12-31 / 학습 내 평가 2025-01-01~2025-06-30 (보완 비교는 여기서만) / 검증 2025-07-01~ (맨 끝 1번)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_v  # noqa: E402

RES = HERE / "results"
FIT_END, VAL_END = pd.Timestamp("2024-12-31"), pd.Timestamp("2025-06-30")
SEED = 42
CAL_COLS = ["동시만기", "월만기", "MSCI", "월말", "연휴전", "연휴후"]


def prepare(min_auction=0.005, min_stocks=50):
    Pn = data_v.build()
    vol = Pn["vol"].copy()
    tot = np.nansum(vol, axis=2)
    sh = vol / np.where(tot > 0, tot, np.nan)[..., None]
    valid = np.isfinite(sh).all(axis=2) & (sh[..., 6] > min_auction)   # 동시호가가 14시 봉에 섞인 날(옛 야후 자료) 제외
    sh[~valid] = np.nan
    cnt = (valid & Pn["uni"]).sum(1)
    good_day = cnt >= min_stocks
    Pn["sh"], Pn["valid"], Pn["good_day"], Pn["tot"] = sh, valid, good_day, np.where(valid, tot, np.nan)
    return Pn


def rolling_nanmean(a, n):
    """a: (D,C,...) → 각 날 t 에 대해 t-n..t-1 nanmean (t 자신 제외)"""
    D = a.shape[0]
    x = np.nan_to_num(a)
    m = np.isfinite(a).astype(float)
    cx = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(x, 0)], 0)
    cm = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(m, 0)], 0)
    out = np.full(a.shape, np.nan)
    cntout = np.zeros(a.shape)
    for t in range(1, D):
        s = max(0, t - n)
        num = cx[t] - cx[s]
        den = cm[t] - cm[s]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = num / den
        cntout[t] = den
    return out, cntout


def rolling_nanmedian(a, n):
    D = a.shape[0]
    out = np.full(a.shape, np.nan)
    for t in range(1, D):
        s = max(0, t - n)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[t] = np.nanmedian(a[s:t], axis=0)
    return out


def last_valid(a):
    """t-1 까지 가장 최근 유효값 (같은 종목)"""
    D = a.shape[0]
    out = np.full(a.shape, np.nan)
    cur = np.full(a.shape[1:], np.nan)
    for t in range(1, D):
        prev = a[t - 1]
        ok = np.isfinite(prev)
        cur = np.where(ok, prev, cur)
        out[t] = cur
    return out


def features(Pn):
    sh = Pn["sh"]
    f = {}
    for n in (5, 10, 20, 40, 60):
        f[f"m{n}"], f[f"c{n}"] = rolling_nanmean(sh, n)
    f["med20"] = rolling_nanmedian(sh, 20)
    f["last1"] = last_valid(sh)
    tot = Pn["tot"]
    lt = np.log(np.where(tot > 0, tot, np.nan))
    lt20, _ = rolling_nanmean(lt, 20)
    f["lv_prev_rel"] = last_valid(lt) - lt20              # 어제 거래량 ÷ 20일 평균 (로그)
    val = np.log(np.where(Pn["val"] > 0, Pn["val"], np.nan))
    f["lval20"], _ = rolling_nanmean(val, 20)             # 20일 평균 거래대금 (로그, 크기)
    close = Pn["px"][..., 6]
    lc = last_valid(close)
    # 어제 수익률: 전날 종가 ÷ 전전날 종가 (같은 종목, 유효한 날 기준)
    lc2 = np.full(lc.shape, np.nan)
    lc2[1:] = lc[:-1]
    f["ret_prev"] = lc / lc2 - 1
    f["absret_prev"] = np.abs(f["ret_prev"])
    # 어제 장중 범위 대신: 어제 09시 비율 − 20일 평균 09시 비율 (아침 쏠림 변화)
    return f


def sample_index(Pn, f, min_hist=10):
    U = Pn["uni"] & Pn["valid"] & Pn["good_day"][:, None] & (f["c20"][..., 0] >= min_hist)
    di, ci = np.where(U)
    return di, ci


def split_masks(Pn, di):
    d = Pn["days"][di]
    return dict(fit=d <= FIT_END, ival=(d > FIT_END) & (d <= VAL_END), learn=d <= VAL_END, oos=d > VAL_END)


def tab_X(Pn, f, di, ci, use_cal=False, use_mkt=False):
    """LightGBM 용 긴 형식: (표본×7구간) 행"""
    n = len(di)
    rows = []
    names = []
    base = []
    for b in range(7):
        cols = [f["m20"][di, ci, b], f["m5"][di, ci, b], f["m60"][di, ci, b], f["last1"][di, ci, b], f["med20"][di, ci, b],
                np.full(n, b), f["lval20"][di, ci], f["lv_prev_rel"][di, ci], f["absret_prev"][di, ci], f["ret_prev"][di, ci]]
        nm = ["평균20", "평균5", "평균60", "어제", "중앙20", "구간", "거래대금20", "어제거래량비", "어제절대수익", "어제수익"]
        if use_mkt:
            cols += [Pn["ks_prev"][di], Pn["nq_prev"][di], np.abs(Pn["nq_prev"][di])]
            nm += ["코스피어제", "나스닥밤", "나스닥밤절대"]
        if use_cal:
            cal = Pn["cal"]
            for k in CAL_COLS + ["요일"]:
                cols.append(cal[k].values[di])
                nm.append(k)
        rows.append(np.column_stack(cols))
        names = nm
    X = np.concatenate(rows, 0)
    return X, names


def normalize(p):
    p = np.clip(p, 1e-4, None)
    return p / p.sum(1, keepdims=True)


def run_lgbm(Pn, f, di, ci, fit_m, pred_m, use_cal=False, use_mkt=False, resid=False, weight_special=1.0, params=None):
    import lightgbm as lgb
    X, names = tab_X(Pn, f, di, ci, use_cal, use_mkt)
    n = len(di)
    y = np.concatenate([Pn["sh"][di, ci, b] for b in range(7)])
    base = np.concatenate([f["m20"][di, ci, b] for b in range(7)])
    tgt = y - base if resid else y
    fm = np.tile(fit_m, 7)
    pm = np.tile(pred_m, 7)
    w = np.ones(len(y))
    if weight_special != 1.0:
        cal = Pn["cal"]
        sp = ((cal["동시만기"].values[di] + cal["MSCI"].values[di] + cal["월만기"].values[di]) > 0)
        w = np.where(np.tile(sp, 7), weight_special, 1.0)
    p = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, seed=SEED, verbose=-1, num_threads=8, deterministic=True)
    if params:
        p.update(params)
    ds = lgb.Dataset(X[fm], tgt[fm], weight=w[fm], feature_name=names, categorical_feature=["구간"])
    m = lgb.train(p, ds, num_boost_round=p.pop("rounds", 300) if "rounds" in p else 300)
    pr = m.predict(X[pm])
    if resid:
        pr = pr + base[pm]
    k = pred_m.sum()
    P = pr.reshape(7, k).T
    imp = pd.Series(m.feature_importance("gain"), index=names).sort_values(ascending=False)
    return normalize(P), imp


def seq_tensor(Pn, f, di, ci, L=20):
    """CNN 입력: 직전 L 개 '유효한 날'이 아니라 직전 L 거래일 (결측은 20일 평균으로 채우고 결측 표시 채널)"""
    sh = Pn["sh"]
    n = len(di)
    X = np.zeros((n, 9, L), dtype=np.float32)
    m20 = f["m20"][di, ci]
    lt = np.log(np.where(Pn["tot"] > 0, Pn["tot"], np.nan))
    for j in range(L):
        t = di - L + j
        okt = t >= 0
        v = np.where(okt[:, None], sh[np.clip(t, 0, None), ci], np.nan)
        miss = ~np.isfinite(v).all(1)
        v = np.where(miss[:, None], m20, v)
        X[:, :7, j] = v
        X[:, 7, j] = miss
        # 거래량 채널: 그날 로그 총거래량 (결측은 아래에서 창 평균으로 채움)
        X[:, 8, j] = np.where(okt, lt[np.clip(t, 0, None), ci], np.nan)
    ch = X[:, 8, :]
    mu = np.nanmean(np.where(np.isfinite(ch), ch, np.nan), axis=1, keepdims=True)
    ch = np.where(np.isfinite(ch), ch, mu) - mu           # 창 평균 대비 (종목 크기 제거)
    X[:, 8, :] = np.nan_to_num(ch)
    return X


def side_tensor(Pn, f, di, ci):
    cal = Pn["cal"]
    cols = [cal[k].values[di] for k in CAL_COLS]
    cols += [(cal["요일"].values[di] == k).astype(float) for k in range(5)]
    cols += [np.nan_to_num(Pn["ks_prev"][di]) * 20, np.nan_to_num(Pn["nq_prev"][di]) * 20,
             np.abs(np.nan_to_num(Pn["nq_prev"][di])) * 20, np.nan_to_num(f["absret_prev"][di, ci]) * 10,
             np.nan_to_num(f["lv_prev_rel"][di, ci]), (np.nan_to_num(f["lval20"][di, ci]) - 22) / 2]
    return np.column_stack(cols).astype(np.float32)


def run_cnn(Pn, f, di, ci, fit_m, pred_m, side=False, resid=False, loss="l1", epochs=12, seed=SEED, X=None, S=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(8)
    if X is None:
        X = seq_tensor(Pn, f, di, ci)
    if S is None:
        S = side_tensor(Pn, f, di, ci)
    Y = Pn["sh"][di, ci].astype(np.float32)
    B = np.log(np.clip(f["m20"][di, ci], 1e-4, None)).astype(np.float32)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = nn.Sequential(nn.Conv1d(9, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.enc2 = nn.Sequential(nn.Linear(S.shape[1], 16), nn.ReLU()) if side else None
            self.dec = nn.Sequential(nn.Linear(32 + (16 if side else 0), 32), nn.ReLU(), nn.Linear(32, 7))

        def forward(self, x, s, b):
            h = self.enc1(x)
            if self.enc2 is not None:
                h = torch.cat([h, self.enc2(s)], 1)
            z = self.dec(h)
            if resid:
                z = z + b
            return torch.softmax(z, 1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, St, Yt, Bt = map(torch.from_numpy, (X, S, Y, B))
    idx = np.where(fit_m)[0]
    for ep in range(epochs):
        np.random.shuffle(idx)
        net.train()
        for s in range(0, len(idx), 512):
            j = torch.from_numpy(idx[s:s + 512])
            p = net(Xt[j], St[j], Bt[j])
            if loss == "l1":
                l = (p - Yt[j]).abs().sum(1).mean()
            else:
                l = -(Yt[j] * torch.log(p + 1e-6)).sum(1).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        j = torch.from_numpy(np.where(pred_m)[0])
        out = net(Xt[j], St[j], Bt[j]).numpy()
    return normalize(out)


def evaluate(Pn, di, ci, P):
    """표본별 L1(×100)·VWAP 차이(bp)"""
    A = Pn["sh"][di, ci]
    px = Pn["px"][di, ci]
    l1 = np.abs(P - A).sum(1) * 100
    vw = (A * px).sum(1)
    ex = (P * px).sum(1)
    bp = np.abs(ex / vw - 1) * 1e4
    return l1, bp


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    mu = x.mean()
    e = x - mu
    g0 = (e @ e) / n
    s = g0
    for k in range(1, lag + 1):
        g = (e[k:] @ e[:-k]) / n
        s += 2 * (1 - k / (lag + 1)) * g
    return mu / np.sqrt(s / n)


def dm_test(Pn, di, loss_a, loss_b):
    """날별 평균 손실 차(a − b) 의 뉴이-웨스트 t. 양수면 b 가 더 좋음"""
    d = pd.Series(loss_a - loss_b).groupby(di).mean()
    return float(d.mean()), float(nw_t(d.values))
