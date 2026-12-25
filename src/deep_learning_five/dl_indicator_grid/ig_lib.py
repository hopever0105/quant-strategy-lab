# -*- coding: utf-8 -*-
"""딥러닝 지표 격자 CNN — 공용 코드: 지표 패널 → 그날 유니버스 안 백분위 → 15일×15지표 격자 → CNN → walk-forward

재사용(KRX 요청 없음)
- dl_candle_cnn/cc_lib : market(유니버스·OHLC·거래대금, 한국 ohlc_panel.load() 상장폐지 포함), 주간 표본 meta(d, code, ret, ret21, t1, t1_21, y, y21),
  wf_blocks(purge·embargo), evaluate(다음 날 진입·주간 비용 다시 계산), ic_series
- dl_candle_cnn/eval_common : 전략 표·10분위·연도별·포트 데이터 검사 (결과 폴더만 이 폴더 results 로 바꿔 씀)

격자: 세로 15 지표(아래 IND 순서, 비슷한 것끼리 이웃) × 가로 최근 15거래일(d−14 … d), 값 = 그날 유니버스(U) 안 백분위(0~1), 없으면 0.5
목표: y21 = d+1 종가 → d+22 종가 수익 > 그날 표본 중앙값 (1-8 meta 그대로), purge 는 t1_21
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path.insert(0, str(STRAT / "deep_learning_five/dl_candle_cnn"))
import cc_lib as C       # noqa: E402
import eval_common as EC  # noqa: E402

C.OUT = HERE / "results"          # eval_common.run 결과를 이 폴더에 저장
C.OUT.mkdir(exist_ok=True)
OUT = C.OUT
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
CB, E, M = C.CB, C.E, C.M
p = C.p

NDAY = 15
IND = ["r1", "r5", "r20", "r60", "r120",          # 수익률 1·5·20·60·120일
       "dma20", "dma200", "pctb20", "stoch14", "rsi14", "macdh",   # 이동평균 이격·볼린저 %B·스토캐스틱·RSI·MACD 히스토그램
       "vol20", "vsurge", "ev20", "lamt20"]        # 20일 변동성·거래대금 급증(5/20)·거래대금 고름(20일 평균/최대)·거래대금 수준(로그)
IND_KO = ["1일 수익", "5일 수익", "20일 수익", "60일 수익", "120일 수익",
          "20일선 이격", "200일선 이격", "볼린저 %B", "스토캐스틱 %K", "RSI(14)", "MACD 히스토그램",
          "20일 변동성", "거래대금 급증", "거래대금 고름", "거래대금 수준"]


def indicators(mk):
    """지표 패널(날짜 × 종목) 15개. 모두 그날 종가까지(과거 방향 계산만)"""
    Cc = mk["C"].astype("float64")
    CF = Cc.ffill(limit=5)
    H = mk["H"].astype("float64")
    Lw = mk["L"].astype("float64")
    R = mk["R"].astype("float64")
    trade = Cc.notna()
    lr = np.log1p(R.fillna(0.0))
    out = {}
    out["r1"] = R.where(trade)
    for n in (5, 20, 60, 120):
        out[f"r{n}"] = np.expm1(lr.rolling(n, min_periods=int(n * 0.75)).sum()).where(trade)
    ma20 = CF.rolling(20, min_periods=15).mean()
    ma200 = CF.rolling(200, min_periods=150).mean()
    sd20 = CF.rolling(20, min_periods=15).std()
    out["dma20"] = (CF / ma20 - 1).where(trade)
    out["dma200"] = (CF / ma200 - 1).where(trade)
    out["pctb20"] = ((CF - (ma20 - 2 * sd20)) / (4 * sd20)).where(trade)
    hh = H.where(trade).rolling(14, min_periods=10).max()
    ll = Lw.where(trade).rolling(14, min_periods=10).min()
    out["stoch14"] = ((CF - ll) / (hh - ll)).where(trade)
    up = R.clip(lower=0).fillna(0.0)
    dn = (-R).clip(lower=0).fillna(0.0)
    au = up.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ad = dn.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi14"] = (au / (au + ad)).where(trade)
    e12 = CF.ewm(span=12, adjust=False, min_periods=12).mean()
    e26 = CF.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = e12 - e26
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macdh"] = ((macd - sig) / CF).where(trade)
    out["vol20"] = R.where(trade).rolling(20, min_periods=15).std()
    A = mk["AMT"].astype("float64").where(trade & (mk["AMT"] > 0))
    a5 = A.rolling(5, min_periods=3).mean()
    a20 = A.rolling(20, min_periods=15).mean()
    out["vsurge"] = (a5 / a20).where(trade)
    out["ev20"] = (a20 / A.rolling(20, min_periods=15).max()).where(trade)
    out["lamt20"] = np.log(a20).where(trade)
    return out


def rank_panels(mk, name, tag=""):
    """지표마다 그날 유니버스 안 백분위(float16). 캐시 work/rank_<시장>.npz"""
    fn = WORK / f"rank_{name}{tag}.npz"
    if fn.exists():
        z = np.load(fn)
        return {k: z[k] for k in IND}
    ind = indicators(mk)
    U = mk["U"].reindex(mk["C"].index).fillna(False).astype(bool)
    out = {}
    for k in IND:
        v = ind[k].where(U).replace([np.inf, -np.inf], np.nan)
        out[k] = v.rank(axis=1, pct=True).values.astype("float16")
    np.savez(fn, **out)
    return out


def grids(mk, meta, name, tag=""):
    """meta 의 (d, code) 마다 15×15 격자. 캐시 work/G_<시장>.npy (N × 15지표 × 15일, float16, 결측 0.5)"""
    fn = WORK / f"G_{name}{tag}.npy"
    if fn.exists():
        return np.load(fn, mmap_mode="r")
    rp = rank_panels(mk, name, tag)
    idx = mk["C"].index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    colpos = pd.Series(np.arange(mk["C"].shape[1]), index=mk["C"].columns)
    di = pos.reindex(meta["d"].values).values
    ci = colpos.reindex(meta["code"].values).values
    assert not np.isnan(di).any() and not np.isnan(ci).any()
    di, ci = di.astype(int), ci.astype(int)
    G = np.empty((len(meta), len(IND), NDAY), dtype="float16")
    rows = di[:, None] + np.arange(-NDAY + 1, 1)[None, :]           # N × 15 (d−14 … d)
    for k, nm in enumerate(IND):
        G[:, k, :] = rp[nm][rows, ci[:, None]]
    G = np.where(np.isfinite(G), G, np.float16(0.5)).astype("float16")
    np.save(fn, G)
    return np.load(fn, mmap_mode="r")


# ---------------------------------------------------------------- 모델
def make_net(ch=(32, 64, 128), drop=0.5, seed=0, k=3):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    pad = k // 2
    net = nn.Sequential(
        nn.Conv2d(1, ch[0], k, padding=pad), nn.BatchNorm2d(ch[0]), nn.LeakyReLU(0.01),
        nn.Conv2d(ch[0], ch[1], k, padding=pad), nn.BatchNorm2d(ch[1]), nn.LeakyReLU(0.01), nn.MaxPool2d(2),   # 15 → 7
        nn.Conv2d(ch[1], ch[2], k, padding=pad), nn.BatchNorm2d(ch[2]), nn.LeakyReLU(0.01), nn.MaxPool2d(2),   # 7 → 3
        nn.Flatten(), nn.Dropout(drop), nn.Linear(ch[2] * 9, 2))
    return net


def make_mlp(nin, hid=(64, 32), drop=0.3, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    layers, c = [], nin
    for h in hid:
        layers += [nn.Linear(c, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.01), nn.Dropout(drop)]
        c = h
    return nn.Sequential(nn.Flatten(), *layers, nn.Linear(c, 2))


def fit_predict(G, meta, tr, te, ycol="y21", seed=0, epochs=6, max_train=300_000, batch=512, lr=5e-4, arch="cnn",
                ch=(32, 64, 128), last_only=False, return_model=False, verbose=True):
    """학습 tr(시간순 마지막 15% 는 조기 종료 검증) → te 예측 확률. 같은 시드 → 같은 결과.
    arch='cnn' 15×15 격자 합성곱 / 'mlp' 격자를 펼친 다층 신경망(last_only=True 면 마지막 날 15개만)"""
    import os
    import torch
    import torch.nn as nn
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "4")))
    rng = np.random.default_rng(seed)
    tr = np.asarray(tr)
    y = meta[ycol].values
    tr = tr[np.isfinite(y[tr])]
    tr = tr[np.argsort(meta["d"].values[tr], kind="stable")]
    cut = int(len(tr) * 0.85)
    trn, val = tr[:cut], tr[cut:]
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    if len(val) > 80_000:
        val = np.sort(rng.choice(val, 80_000, replace=False))
    if arch == "cnn":
        net = make_net(ch=ch, seed=seed)
    else:
        net = make_mlp(len(IND) * (1 if last_only else NDAY), seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()

    def xb_of(b):
        x = np.asarray(G[b], dtype=np.float32) - 0.5
        if arch == "cnn":
            return torch.from_numpy(x[:, None])
        if last_only:
            x = x[:, :, -1]
        return torch.from_numpy(x.reshape(len(b), -1))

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
        perm = rng.permutation(trn)
        for s in range(0, len(perm), batch):
            b = np.sort(perm[s:s + batch])
            if len(b) < 2:
                continue
            yb = torch.from_numpy(y[b].astype(np.int64))
            opt.zero_grad()
            loss = lossf(net(xb_of(b)), yb)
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
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    pt = predict(np.asarray(te))
    return (pt, net) if return_model else pt


def logit_predict(G, meta, tr, te, ycol="y21", last_only=True, C_=1.0):
    """대조군: 로지스틱 회귀(마지막 날 15개 또는 225개 전부)"""
    from sklearn.linear_model import LogisticRegression
    y = meta[ycol].values
    tr = np.asarray(tr)
    tr = tr[np.isfinite(y[tr])]
    if len(tr) > 600_000:
        tr = np.sort(np.random.default_rng(0).choice(tr, 600_000, replace=False))

    def xs(ix):
        x = np.asarray(G[np.sort(ix)], dtype=np.float32) - 0.5
        return x[:, :, -1] if last_only else x.reshape(len(ix), -1)
    tr = np.sort(tr)
    m = LogisticRegression(C=C_, max_iter=300)
    m.fit(xs(tr), y[tr].astype(int))
    te = np.asarray(te)
    order = np.argsort(te, kind="stable")
    out = np.empty(len(te))
    out[order] = m.predict_proba(xs(te[order]))[:, 1]
    return out, m


def run_wf(G, meta, mk, tag, name, kind="cnn", seeds=(0, 1), ycol="y21", t1col="t1_21", **kw):
    """블록 walk-forward(블록마다 work/part_* 저장 → 끊겨도 이어받기). 결과 work/pred_<tag>_<시장>.pkl"""
    fn = WORK / f"pred_{tag}_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    pred = np.full(len(meta), np.nan)
    coefs = []
    t0 = time.time()
    for tr, te, a in C.wf_blocks(meta, t1col=t1col, cidx=mk["C"].index):
        part = WORK / f"part_{tag}_{name}_{a}.npy"
        if part.exists():
            pred[te] = np.load(part)
            continue
        ps = []
        for s in seeds:
            t1 = time.time()
            if kind == "logit15":
                pr_, m = logit_predict(G, meta, tr, te, ycol=ycol, last_only=True)
                coefs.append(pd.Series(m.coef_[0], index=IND, name=a))
            elif kind == "logit225":
                pr_, m = logit_predict(G, meta, tr, te, ycol=ycol, last_only=False)
            else:
                pr_ = fit_predict(G, meta, tr, te, ycol=ycol, seed=s, arch=kind, **kw)
            ps.append(pr_)
            p(f"  [{tag}] {name} 블록 {a}: 학습 {len(tr):,} → 검증 {len(te):,}, 시드 {s}, {time.time() - t1:.0f}초")
            if kind.startswith("logit"):
                break
        pe = np.mean(ps, 0)
        np.save(part, pe)
        pred[te] = pe
    out = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
    out["p"] = pred
    out = out[out["p"].notna()].reset_index(drop=True)
    pd.to_pickle(out, fn)
    if coefs:
        pd.DataFrame(coefs).to_csv(OUT / f"coef_{tag}_{name}.csv", encoding="utf-8-sig")
    p(f"{name} {tag} 끝: 예측 {len(out):,}, {time.time() - t0:.0f}초")
    return out
