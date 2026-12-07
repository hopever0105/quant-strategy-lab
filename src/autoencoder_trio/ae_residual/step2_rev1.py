# -*- coding: utf-8 -*-
"""보완 1: 잔차를 '가린 복원' 기준으로 바꾸기 · 요인 수 · 복원 오차 조건
① 가린 복원: P = z 누적합을 55일째 0 으로 맞춘 경로(P − P[54]). 앞 55일만 보고 마지막 5일 기대 경로를 만든 뒤
   잔차 = 실제 P[59] − 기대 P[59] → 점수 −잔차
   - pca_mask: 학습 표본 P 로 주성분 4개 → 검증 표본은 앞 55일로 요인값을 최소제곱으로 구해 마지막 5일 복원
   - ae_mask : 신경망 55 → 32 → 4 → 32 → 5(마지막 5일 예측), 시드 0·1
② 요인 수: ae_res5 를 k = 2·8 로(기본 4)
③ 복원 오차 조건(가설 ④): ae_err 세 구간(날짜마다)별 rev5 IC, 그리고 오차 상위 3분의 1은 중립으로 둔 rev5(rev5_lowerr)
출력: results/2_전략.csv·2_분위.csv·2_연도별.csv·2_데이터검사_포트.csv, results/2_오차구간_IC.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import ar_lib as A

sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["KR", "US"]
C, EC = A.C, A.EC
START = pd.Timestamp("2005-01-01")
p = A.p
t0 = time.time()
ICR = []


def anchored(name):
    fn = A.WORK / f"panch_{name}.npy"
    if fn.exists():
        return np.load(fn)
    r, _ = A.paths(name)
    sd = r.std(1, keepdims=True)
    z = r / np.maximum(sd, 1e-3)
    P = np.cumsum(z, 1)
    P = (P - P[:, [54]]).astype(np.float32)
    np.save(fn, P)
    return P


def fit_mask_nn(P, tr, te, seed=0, epochs=8, max_train=300_000, batch=2048, lr=1e-3):
    import torch
    import torch.nn as nn
    torch.set_num_threads(int(os.environ.get("CC_THREADS", "4")))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trn = np.asarray(tr)
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    X = torch.from_numpy(np.ascontiguousarray(P[trn, :55]))
    Y = torch.from_numpy(np.ascontiguousarray(P[trn, 55:]))
    net = nn.Sequential(nn.Linear(55, 32), nn.Tanh(), nn.Linear(32, 4), nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 5))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(X)))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = ((net(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    out = np.empty((len(te), 5), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(te), 50_000):
            out[i:i + 50_000] = net(torch.from_numpy(np.ascontiguousarray(P[te[i:i + 50_000], :55]))).numpy()
    return out


def fit_mask_pca(P, tr, te, k=4, seed=0, max_train=300_000):
    rng = np.random.default_rng(seed)
    trn = np.asarray(tr)
    if len(trn) > max_train:
        trn = np.sort(rng.choice(trn, max_train, replace=False))
    Atr = P[trn].astype(np.float64)
    mu = Atr.mean(0)
    _, _, Vt = np.linalg.svd(Atr - mu, full_matrices=False)
    V = Vt[:k].T                                  # 60 × k
    B = P[te].astype(np.float64) - mu
    coef, *_ = np.linalg.lstsq(V[:55], B[:, :55].T, rcond=None)   # k × n
    rec = (V[55:] @ coef).T + mu[55:]
    return rec.astype(np.float32)


def mask_wf(P, meta, name, tag, kind):
    fn = A.WORK / f"mrec_{tag}_{name}.npy"
    if fn.exists():
        return np.load(fn)
    mk = C.market(name)
    rec = np.full((len(P), 5), np.nan, dtype=np.float32)
    for tr, te, a in C.wf_blocks(meta, t1col="t1_21", cidx=mk["C"].index):
        part = A.WORK / f"part_{tag}_{name}_{a}.npy"
        if part.exists():
            rec[te] = np.load(part)
            continue
        t1 = time.time()
        if kind == "pca":
            out = fit_mask_pca(P, tr, te)
        else:
            out = np.mean([fit_mask_nn(P, tr, te, seed=s) for s in (0, 1)], 0)
        np.save(part, out)
        rec[te] = out
        p(f"  [{tag}] {name} 블록 {a}: {time.time() - t1:.0f}초, 기대 5일 경로 끝 평균 {np.mean(out[:, -1]):+.3f}")
    np.save(fn, rec)
    return rec


def save(meta, name, tag, v):
    pr = A.pred_frame(meta, v)
    pr = pr[pr["d"] >= START].reset_index(drop=True)
    pd.to_pickle(pr, A.WORK / f"pred_{tag}_{name}.pkl")
    return pr


items = []
for name in names:
    EC.mk_of(name)
    meta = A.meta_of(name)
    r, c = A.paths(name)
    P = anchored(name)
    out = {}
    for tag, kind in [("pca_mask", "pca"), ("ae_mask", "nn")]:
        rec = mask_wf(P, meta, name, tag, kind)
        res = P[:, 59] - rec[:, 4]
        out[tag] = save(meta, name, tag, -res)
        ok = ~np.isnan(rec[:, 0])
        p(f"  {name} {tag}: 실제 끝 − 기대 끝 표준편차 {np.nanstd(res):.3f} (rev5z 표준편차 {np.std(P[ok, 59]):.3f}), 기대 끝과 실제 끝 상관 {np.corrcoef(rec[ok, 4], P[ok, 59])[0, 1]:.3f}")
    for k in (2, 8):
        rec = A.recon_wf(c, meta, name, f"ae{k}", kind="ae", seeds=(0, 1), k=k)
        e = c - rec
        out[f"ae_res5_k{k}"] = save(meta, name, f"ae_res5_k{k}", np.where(np.isnan(rec[:, 0]), np.nan, -e[:, -5:].mean(1)))
    # ③ 오차 구간별 rev5 IC
    err = pd.read_pickle(A.WORK / f"pred_ae_err_{name}.pkl")[["d", "code", "p"]].rename(columns={"p": "nerr"})
    rv = pd.read_pickle(A.WORK / f"pred_rev5_{name}.pkl")
    x = rv.merge(err, on=["d", "code"])
    x["et"] = x.groupby("d")["nerr"].transform(lambda s: pd.qcut(-s.rank(method="first"), 3, labels=False))   # 0 = 오차 작음
    for t_ in range(3):
        g = x[x["et"] == t_]
        ic = g.groupby("d").apply(lambda h: h["p"].rank().corr(h["ret"].rank()) if len(h) > 20 else np.nan).dropna()
        ICR.append({"시장": name, "복원 오차 구간(0=작음)": t_, "rev5 주 IC": ic.mean(), "t": ic.mean() / ic.std() * np.sqrt(len(ic)), "주 수": len(ic)})
        p(f"  {name} 오차 구간 {t_}: rev5 IC {ic.mean():.4f} (t {ic.mean() / ic.std() * np.sqrt(len(ic)):.2f})")
    x["rk"] = x.groupby("d")["p"].rank(pct=True)
    x["p2"] = np.where(x["et"] == 2, 0.5, x["rk"])
    pr = x[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
    pr["p"] = x["p2"].values
    pd.to_pickle(pr, A.WORK / f"pred_rev5_lowerr_{name}.pkl")
    out["rev5_lowerr"] = pr
    for k_, d in out.items():
        items += [(f"{k_} 주간 상위10", name, d, {"q": 0.1, "freq": "W", "target": "ret"}),
                  (f"{k_} 주간 하위10 제외", name, d, {"q": 0.9, "freq": "W", "target": "ret"}),
                  (f"{k_} 월간 하위10 제외", name, d, {"q": 0.9, "freq": "M", "target": "ret21"})]
    p(f"  {name} 준비 {time.time() - t0:.0f}초")
pd.DataFrame(ICR).to_csv(A.OUT / "2_오차구간_IC.csv", index=False, encoding="utf-8-sig")
EC.run("2", items, cost_mults=(1.0,), log=p)
p(f"끝 {time.time() - t0:.0f}초")
