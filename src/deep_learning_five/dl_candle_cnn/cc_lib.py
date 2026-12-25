# -*- coding: utf-8 -*-
"""딥러닝 캔들차트 CNN — 공용 코드: 데이터 → 표본(20일 창) → 그림 → 합성곱 신경망 → walk-forward → 포트폴리오 평가

재사용(KRX 요청 없음)
- bollinger_chart_rules/double_bollinger_rsi/kl_lib.market : bb_lib.market(유니버스·종가, 한국 ohlc_panel.load() 상장폐지 포함) + 시가·고가·저가
  (한국 ohlc_panel.load() o·h·l, 미국 us_price 시가·고가·저가 × 수정종가/종가)
- ml_tree_rank/tr_lib.amount : 거래대금(한국 dual_momentum load_kr = ohlc_panel.load() 경유, 미국 종가 × 거래량)
- ml_cv_label/ml_cv : 표본 날짜(매주 마지막 거래일)·walk_forward(purge·embargo)
- ml_cv_label/cv_bt : 동일가중 비교·엔진 백테스트·요인

그림(Jiang·Kelly·Xiu 형식을 줄인 것): 높이 48(가격 38 + 빈 줄 0 + 거래량 10) × 폭 60(하루 3픽셀)
- 하루 j: 열 3j = 시가 점, 열 3j+1 = 저가~고가 막대, 열 3j+2 = 종가 점, 이동평균(20일) 점은 열 3j+1, 거래량 막대는 열 3j+1
- 가격·이동평균은 창 안 최저(저가·이동평균)~최고(고가·이동평균)로 0~1, 거래대금은 창 안 최대로 0~1 → 가격 수준 정보 없음
- 거래 안 한 날(종가 없음)은 빈 열

표본: 매주 마지막 거래일 d, 유니버스 안 종목, 창 20일 중 15일 이상 거래
레이블: y = (d+1 종가 → d+6 종가 수익 > 그날 표본 중앙값). ret = 그 5일 수익, t1 = d+6 날짜. 21일 판(ret21, t1_21)도 저장.
포트폴리오: 비중은 d 다음 거래일(d+1)에 정해 d+1 종가부터 보유(엔진은 비중 날짜 종가 진입) → 신호 다음 날 진입.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "bollinger_chart_rules/double_bollinger_rsi"))
sys.path.insert(0, str(STRAT / "ml_tree_rank"))
import kl_lib as KL    # noqa: E402
import tr_lib as T     # noqa: E402

M, CB, E, L = T.M, T.CB, T.E, T.L
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)

WIN = 20
HP, HV = 38, 10          # 가격 칸 높이, 거래량 칸 높이
IMG_H, IMG_W = HP + HV, 3 * WIN


def p(s):
    print(s, flush=True)


# ---------------------------------------------------------------- 데이터
def market(name):
    mk = KL.market(name)
    mk["AMT"] = T.amount(mk)
    return mk


def samples(mk, win=WIN, start="2001-01-01", tag=""):
    """반환 meta(DataFrame: d, code, ret, ret21, t1, t1_21, y, y21, 단순 특징), X(float16, N×6×win: o,h,l,c,ma,vol 0~1)"""
    name = mk["name"]
    fm = WORK / f"meta_{name}_{win}{tag}.pkl"
    fx = WORK / f"X_{name}_{win}{tag}.npy"
    if fm.exists() and fx.exists():
        return pd.read_pickle(fm), np.load(fx, mmap_mode="r")
    C = mk["C"].astype("float64")
    O, H, Lw = mk["O"].astype("float64"), mk["H"].astype("float64"), mk["L"].astype("float64")
    CF = C.ffill()
    MA = CF.rolling(20, min_periods=20).mean()
    A = mk["AMT"].reindex_like(C).fillna(0.0)
    R = mk["R"].astype("float64").fillna(0.0)
    U = mk["U"]
    idx = C.index
    pos = {d: i for i, d in enumerate(idx)}
    ev = [d for d in M.event_dates(mk, "W") if d >= pd.Timestamp(start) and d in pos]
    Cv, Ov, Hv, Lv, MAv, Av, Rv, CFv = (x.values for x in (C, O, H, Lw, MA, A, R, CF))
    col_ix = {c: j for j, c in enumerate(C.columns)}
    metas, Xs = [], []
    n_end = len(idx)
    for d in ev:
        i = pos[d]
        if i - win + 1 < 0 or i + 22 >= n_end + 22:
            continue
        u = U.loc[d]
        cols = np.array([col_ix[c] for c in u[u].index])
        if len(cols) == 0:
            continue
        sl = slice(i - win + 1, i + 1)
        c = Cv[sl][:, cols]
        ok = (np.isfinite(c).sum(0) >= 15) & np.isfinite(Cv[i, cols]) & np.isfinite(MAv[i, cols])
        if not ok.any():
            continue
        cols = cols[ok]
        c = Cv[sl][:, cols]
        o, h, l_, ma, a = Ov[sl][:, cols], Hv[sl][:, cols], Lv[sl][:, cols], MAv[sl][:, cols], Av[sl][:, cols]
        trade = np.isfinite(c)
        lo = np.fmin(np.nanmin(np.where(trade, l_, np.nan), 0), np.nanmin(ma, 0))
        hi = np.fmax(np.nanmax(np.where(trade, h, np.nan), 0), np.nanmax(ma, 0))
        rng = np.where(hi - lo > 0, hi - lo, np.nan)

        def nz(x):
            return (x - lo) / rng

        am = np.nanmax(np.where(trade, a, 0.0), 0)
        vol = np.where(trade, a / np.where(am > 0, am, np.nan), np.nan)
        X = np.stack([nz(np.where(trade, o, np.nan)), nz(np.where(trade, h, np.nan)), nz(np.where(trade, l_, np.nan)),
                      nz(c), nz(ma), vol], 0)                     # 6 × win × n
        X = np.transpose(X, (2, 0, 1))                             # n × 6 × win
        good = np.isfinite(rng)
        # 레이블: d+1 종가 → d+6 / d+22 종가 (상장폐지 뒤 수익은 0으로 이어짐)
        def fwd(h_):
            if i + 1 + h_ >= n_end:
                return np.full(len(cols), np.nan), None
            seg = Rv[i + 2:i + 2 + h_][:, cols]
            return np.prod(1 + seg, 0) - 1, idx[i + 1 + h_]
        r5, t5 = fwd(5)
        r21, t21 = fwd(21)
        # 단순 특징(대조·설명용): 그날 종가까지
        cf = CFv[:i + 1, cols]
        r5b = cf[-1] / cf[-6] - 1
        r20b = cf[-1] / cf[-21] - 1 if i >= 21 else np.full(len(cols), np.nan)
        rr = Rv[i - 19:i + 1, cols]
        vol20 = rr.std(0)
        last_cl = X[:, 3, -1]                                      # 창 안 종가 위치(0~1)
        hl = h[-1] - l_[-1]
        day_cl = np.where(hl > 0, (c[-1] - l_[-1]) / np.where(hl > 0, hl, 1), 0.5)
        a5 = np.nanmean(a[-5:], 0)
        a20 = np.nanmean(a, 0)
        vsurge = np.where(a20 > 0, a5 / np.where(a20 > 0, a20, 1), np.nan)
        dd = pd.DataFrame({"d": d, "code": C.columns[cols], "ret": r5, "ret21": r21,
                           "t1": t5 if t5 is not None else pd.NaT, "t1_21": t21 if t21 is not None else pd.NaT,
                           "r5": r5b, "r20": r20b, "vol20": vol20, "cl20": last_cl, "cl1": day_cl, "vsurge": vsurge})
        dd = dd[good].reset_index(drop=True)
        metas.append(dd)
        Xs.append(X[good].astype("float16"))
    meta = pd.concat(metas, ignore_index=True)
    X = np.concatenate(Xs, 0)
    for k, h_ in (("y", "ret"), ("y21", "ret21")):
        med = meta.groupby("d")[h_].transform("median")
        meta[k] = np.where(meta[h_].notna(), (meta[h_] > med).astype(float), np.nan)
    meta["rk"] = meta.groupby("d")["ret"].rank(pct=True)
    pd.to_pickle(meta, fm)
    np.save(fx, X)
    return meta, np.load(fx, mmap_mode="r")


# ---------------------------------------------------------------- 그림
def render(xb):
    """xb: torch float (B, 6, win) → (B, 1, 48, 3·win) 0/1 그림. NaN 은 빈칸"""
    import torch
    B, _, w = xb.shape
    dev = xb.device
    img = torch.zeros(B, IMG_H, 3 * w, device=dev)
    pr = torch.nan_to_num(xb[:, :5], nan=-1.0)
    rows = torch.round(pr.clamp(max=1.0) * (HP - 1))              # 0 = 아래
    rows = torch.where(pr < 0, torch.full_like(rows, -1), rows)
    ry = torch.arange(HP, device=dev).view(1, HP, 1).float()
    o, h, l_, c, ma = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]   # B × w
    has = (c >= 0)
    # 시가 점(열 3j), 종가 점(열 3j+2), 막대·이동평균(열 3j+1)
    opn = (ry == o.unsqueeze(1)) & has.unsqueeze(1)
    cls = (ry == c.unsqueeze(1)) & has.unsqueeze(1)
    bar = (ry >= l_.unsqueeze(1)) & (ry <= h.unsqueeze(1)) & has.unsqueeze(1)
    mav = (ry == ma.unsqueeze(1)) & (ma >= 0).unsqueeze(1)
    pim = torch.zeros(B, HP, 3 * w, device=dev)
    pim[:, :, 0::3] = opn.float()
    pim[:, :, 1::3] = (bar | mav).float()
    pim[:, :, 2::3] = cls.float()
    img[:, HV:, :] = pim                                            # 위쪽이 가격(행 HV..), 아래가 거래량 — 행 0 이 아래라고 보고 뒤집지 않음
    v = torch.nan_to_num(xb[:, 5], nan=0.0)
    vh = torch.round(v.clamp(0, 1) * HV)                            # 0~HV 픽셀
    vy = torch.arange(HV, device=dev).view(1, HV, 1).float()
    vim = (vy < vh.unsqueeze(1)).float()
    img[:, :HV, 1::3] = vim
    return img.unsqueeze(1)


# ---------------------------------------------------------------- 모델
def make_net(ch=(32, 64, 128), drop=0.5, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    layers = []
    cin = 1
    for k, co in enumerate(ch):
        layers += [nn.Conv2d(cin, co, (5, 3), padding=(2, 1), stride=((3, 1) if k == 0 else (1, 1)), dilation=((2, 1) if k == 0 else (1, 1))),
                   nn.BatchNorm2d(co), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1))]
        cin = co
    feat = nn.Sequential(*layers)
    with torch.no_grad():
        n = feat(torch.zeros(1, 1, IMG_H, IMG_W)).numel()
    return nn.Sequential(feat, nn.Flatten(), nn.Dropout(drop), nn.Linear(n, 2))


def fit_predict(X, meta, tr, te, ycol="y", seed=0, epochs=4, max_train=250_000, batch=256, lr=1e-4, ch=(32, 64, 128),
                verbose=True, return_model=False):
    """학습 표본 tr(시간순 마지막 15% 는 조기 종료 검증), 검증 표본 te 예측 확률(상위 쪽). 같은 시드 → 같은 결과"""
    import torch
    import torch.nn as nn
    import os
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "8")))
    rng = np.random.default_rng(seed)
    tr = np.asarray(tr)
    tr = tr[np.isfinite(meta[ycol].values[tr])]
    tr = tr[np.argsort(meta["d"].values[tr], kind="stable")]
    cut = int(len(tr) * 0.85)
    trn, val = tr[:cut], tr[cut:]
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    if len(val) > 60_000:
        val = np.sort(rng.choice(val, 60_000, replace=False))
    y = meta[ycol].values
    net = make_net(ch=ch, seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()

    def batches(ix, shuffle):
        ix = rng.permutation(ix) if shuffle else ix
        for s in range(0, len(ix), batch):
            b = np.sort(ix[s:s + batch])
            xb = torch.from_numpy(np.asarray(X[b], dtype=np.float32))
            yield b, render(xb)

    def predict(ix):
        net.eval()
        out = np.empty(len(ix))
        with torch.no_grad():
            k = 0
            for s in range(0, len(ix), 2048):
                b = ix[s:s + 2048]
                xb = torch.from_numpy(np.asarray(X[np.sort(b)], dtype=np.float32))
                order = np.argsort(np.argsort(b))   # b 가 정렬돼 있으면 그대로
                pr = torch.softmax(net(render(xb)), 1)[:, 1].numpy()
                out[k:k + len(b)] = pr[order]
                k += len(b)
        return out

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        tl, nb = 0.0, 0
        for b, xb in batches(trn, True):
            yb = torch.from_numpy(y[b].astype(np.int64))
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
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
            if bad >= 1:
                break
    net.load_state_dict(best_state)
    pt = predict(np.asarray(te))
    return (pt, net) if return_model else pt


def wf_blocks(meta, starts=(2005, 2008, 2011, 2014, 2017, 2020, 2023), last=2027, embargo_days=5, t1col="t1", cidx=None):
    """블록 walk-forward: 블록 [s, 다음 s) 검증, 학습은 t1 < 블록 첫 거래일 − embargo 거래일인 그 전 표본 전부(확장 창)"""
    d = meta["d"].values
    t1 = meta[t1col].values
    out = []
    bounds = list(starts) + [last]
    for a, b in zip(bounds[:-1], bounds[1:]):
        s0 = pd.Timestamp(f"{a}-01-01")
        s1 = pd.Timestamp(f"{b}-01-01")
        te = np.where((d >= np.datetime64(s0)) & (d < np.datetime64(s1)))[0]
        if len(te) == 0:
            continue
        first = d[te].min()
        if cidx is not None:
            k = cidx.searchsorted(first)
            lim = cidx[max(k - embargo_days, 0)]
        else:
            lim = first - np.timedelta64(7, "D")
        tr = np.where((t1 < np.datetime64(lim)) & pd.notna(t1))[0]
        out.append((tr, te, a))
    return out


def run_wf(X, meta, cidx, tag, ycol="y", t1col="t1", seeds=(0,), **kw):
    """블록 walk-forward 예측(시드 평균). 캐시 work/pred_<tag>.pkl"""
    fn = WORK / f"pred_{tag}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    pred = np.full(len(meta), np.nan)
    for tr, te, a in wf_blocks(meta, t1col=t1col, cidx=cidx):
        ps = []
        for s in seeds:
            t0 = time.time()
            p(f"  [{tag}] 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, 시드 {s}")
            ps.append(fit_predict(X, meta, tr, te, ycol=ycol, seed=s, **kw))
            p(f"    {time.time() - t0:.0f}초")
        pred[te] = np.mean(ps, 0)
    out = meta[["d", "code", "ret", "ret21", "rk", "y"]].copy()
    out["p"] = pred
    out = out[out["p"].notna()].reset_index(drop=True)
    pd.to_pickle(out, fn)
    return out


# ---------------------------------------------------------------- 평가
def next_day_map(mk):
    idx = mk["C"].index
    return {d: idx[i + 1] for i, d in enumerate(idx[:-1])}


def weights(pr, score="p", q=0.1, buffer=None, freq="W", nd=None):
    """표본일 d 의 예측으로 상위·하위 q 동일가중. freq='M' 이면 월 마지막 표본일만. 비중 날짜는 d+1(다음 날 진입)"""
    db = pr[pr[score].notna()].copy()
    if freq == "M":
        db = CB.month_points(db.rename(columns={score: "p"}) if score != "p" else db)
        if score != "p":
            db = db.rename(columns={"p": score})
    W, WS = CB.weights_from(db, score=score, q=q, buffer=buffer)
    if nd is not None:
        W = {nd[d]: w for d, w in W.items() if d in nd}
        WS = {nd[d]: w for d, w in WS.items() if d in nd}
    return W, WS


def ic_series(pr, score="p", target="ret"):
    ic = pr.groupby("d").apply(lambda g: g[score].rank().corr(g[target].rank()) if len(g) > 20 else np.nan).dropna()
    return ic


def evaluate(mk, pr, ew, tag, score="p", q=0.1, buffer=None, freq="W", cost_mult=1.0, nd=None, target="ret"):
    nd = nd or next_day_map(mk)
    W, WS = weights(pr, score=score, q=q, buffer=buffer, freq=freq, nd=nd)
    met, res = CB.evaluate(mk, W, WS, ew, mk["name"], tag, cost_mult=cost_mult)
    # cv_bt 의 '롱숏 연 비용 뒤'는 월 리밸런싱 전제(리밸런싱 1회 비용 × 12)라 주간에는 비용을 덜 뺌 → 실제 회전율 합으로 다시 계산
    Rr = mk["R"].astype("float64").fillna(0.0)
    resb = E.backtest(Rr, mk["rf"], WS, cost=mk["cost"] * cost_mult, end=mk["U"].index[-1])
    yrs = len(res["ret"]) / 252
    tl, ts = float(pd.Series(res["turn"]).sum()), float(pd.Series(resb["turn"]).sum())
    met["롱숏 연 비용 뒤"] = met["롱숏 월(비용 전)"] * 12 - 2 * (tl + ts) / yrs * mk["cost"] * cost_mult
    met["매수쪽 연 회전율"] = tl / yrs
    met["매도쪽 연 회전율"] = ts / yrs
    ic = ic_series(pr, score, target)
    met.update({"주 IC": ic.mean(), "주 IC t": ic.mean() / ic.std() * np.sqrt(len(ic))})
    return met, res, W, WS
