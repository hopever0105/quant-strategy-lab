# -*- coding: utf-8 -*-
"""보고서 전 추가 점검(MLP 횡단면 예측). A~F·H 는 저장된 예측만 쓰고, P 만 신경망을 다시 학습한다.
 A <시장>  세 모델과 묶음을 같은 달끼리 짝지어 비교 + 시장 국면별·코스피 등락별 초과
 C         회전율을 후보와 맞춘 무작위 점수 100개
 D         사람이 쓴 국면 규칙(아래: 고베타+많이 빠진 종목, 위: 52주 고점+모멘텀+저베타)과 비교
 F         거래대금·시가총액 구간별, 살 수 없는 상한가, 보유 종목의 거래대금
 H         같은 예측을 1~3주 늦게 매매
 P <번호>  시장 특징을 섞는 위약을 다른 순서로 반복(시드 0·1·2)
실매매 없음. KRX 요청 없음.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

import mx_lib as A

sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
job = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ("KR", "US") else "KR"
mk = M.market(name)
KEY = ["d", "code", "ret", "rk", "t1"]


def sv(d, f):
    d.to_csv(A.OUT / f, index=False, encoding="utf-8-sig"); print("\n" + f + "\n" + d.round(4).to_string())


def nw(x, k=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    e = x - x.mean(); n = len(x); v = e @ e / n
    for j in range(1, k + 1):
        v += 2 * (1 - j / (k + 1)) * (e[j:] @ e[:-j]) / n
    return x.mean(), x.mean() / np.sqrt(v / n)


def mon(r):
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def cand():
    tree = A.restrict(A.tree_pred(name, "reg_all"), pd.read_pickle(A.WORK / f"pred_{name}_base.pkl"))
    a, b = (A.restrict(pd.read_pickle(A.WORK / f"pred_{name}_{t}.pkl"), tree) for t in ("mkt_yd", "mkt_yd_s345"))
    x = a.merge(b[["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"])
    x["p"] = (x["p"] + x["q"]) / 2
    return x.drop(columns="q")


def ravg(prs):
    o = prs[0][KEY].copy(); s = 0
    for i, x in enumerate(prs):
        y = x[["d", "code"]].assign(**{f"q{i}": x.groupby("d")["p"].rank(pct=True)})
        o = o.merge(y, on=["d", "code"])
    o["p"] = o[[f"q{i}" for i in range(len(prs))]].mean(axis=1)
    return o[KEY + ["p"]]


C0 = cand()
EW = CB.ew_ret(mk, CB.month_points(C0)["d"].min())


def go(pr, q=.1, buffer=.3, ew=EW):
    met, res, W, _ = T.strat(mk, pr, ew, "x", q=q, buffer=buffer)
    return met, res["ret"], W


def row(lab, met, r, base=None):
    m = mon(r) - mon(EW.reindex(r.index).fillna(0))
    a, t = nw(m)
    o = {"규칙": lab, "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "샤프": met["샤프"], "회전율": met["연 회전율(편도)"], "알파": met["동일가중 대비 알파"], "알파 t": met["동일가중 대비 t"],
         "앞 t": met["앞 동일가중 대비 t"], "뒤 t": met["뒤 동일가중 대비 t"], "초과 연": a * 12, "초과 t": t}
    if base is not None:
        x, u = nw((mon(base) - mon(r)).dropna()); o.update({"후보 - 이 규칙 연": x * 12, "차이 t": u})
    return o


BF = T.base_frame(mk)
MK = C0[["d"]].drop_duplicates().merge(BF.drop_duplicates("d")[["d"] + T.MKTF], on="d").set_index("d")
if job == "A":
    tm, ca = A.restrict(A.tree_mkt_avg(name), C0), A.restrict(A.ca_pred(name, "mkt600"), C0)
    base = A.restrict(pd.read_pickle(A.WORK / f"pred_{name}_base.pkl"), C0)
    S = {"MLP": C0, "LightGBM + 국면": tm, "조건부 오토인코더": ca, "MLP, 국면 정보 없음": base, "LightGBM + 오토인코더": ravg([tm, ca]), "MLP + LightGBM": ravg([C0, tm]), "세 모델 묶음": ravg([C0, tm, ca])}
    R, rows = {}, []
    for k, pr in S.items():
        met, r, W = go(pr); R[k] = r
        rows.append({"시장": name, **row(k, met, r, R["MLP"])})
    sv(pd.DataFrame(rows), f"5_A_짝비교_{name}.csv")
    x, u = nw((mon(R["세 모델 묶음"]) - mon(R["LightGBM + 오토인코더"])).dropna()); print("묶음에 MLP 를 더한 몫", x * 12, u)
    pd.DataFrame({**R, "동일가중": EW.reindex(R["MLP"].index), "지수": mk["bench"].reindex(R["MLP"].index)}).to_pickle(A.WORK / f"chk_daily_{name}.pkl")
    ex = pd.DataFrame({k: mon(r) - mon(EW.reindex(r.index).fillna(0)) for k, r in R.items()})
    st = (MK["mkt_tr"] > 0); st.index = st.index.to_period("M") + 1
    bm = mon(mk["bench"].reindex(R["MLP"].index).fillna(0))
    g = {"지수가 200일선 위": st.reindex(ex.index).fillna(False).astype(bool), "지수가 200일선 아래": ~st.reindex(ex.index).fillna(True).astype(bool), "지수가 오른 달": bm > 0, "지수가 내린 달": bm <= 0,
         "지수가 동일가중보다 3%p 넘게 이긴 달": (bm - mon(EW.reindex(R["MLP"].index))) > .03}
    rows = []
    for lab, k in g.items():
        for c in ("MLP", "LightGBM + 국면", "조건부 오토인코더", "세 모델 묶음"):
            a, t = nw(ex.loc[k, c]); rows.append({"시장": name, "구간": lab, "달 수": int(k.sum()), "모델": c, "초과 월": a, "t": t})
    sv(pd.DataFrame(rows), f"5_A_국면별_{name}.csv")

if job == "C":
    met, r, W = go(C0); tgt = met["연 회전율(편도)"]
    dl = sorted(C0["d"].unique()); codes = C0["code"].unique(); rng = np.random.default_rng(11)
    idx = C0["d"].map({d: i for i, d in enumerate(dl)}).values, C0["code"].map({c: i for i, c in enumerate(codes)}).values
    rows = []
    for s in range(int(sys.argv[3]) if len(sys.argv) > 3 else 100):
        rho = float(sys.argv[2]) if len(sys.argv) > 2 else .67; z = np.empty((len(dl), len(codes))); z[0] = rng.standard_normal(len(codes))
        for i in range(1, len(dl)):
            z[i] = rho * z[i - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(codes))
        m2, r2, _ = go(C0[KEY].assign(p=z[idx]))
        rows.append({"시장": name, "번호": s, "연수익": m2["연수익(CAGR)"], "알파": m2["동일가중 대비 알파"], "t": m2["동일가중 대비 t"], "회전율": m2["연 회전율(편도)"]})
        if s == 2:
            print("회전율", tgt, [x["회전율"] for x in rows], flush=True)
    d = pd.DataFrame(rows); d.to_csv(A.OUT / f"5_C_무작위_{name}.csv" if len(d) > 9 else A.WORK / "tmp_C.csv", index=False, encoding="utf-8-sig"); print(d.describe().round(3).to_string())

if job == "D":
    _, rc, _ = go(C0)
    b = C0[KEY].merge(BF[["d", "code", "beta", "r21", "hi52", "mom12_1", "vol60", "mkt_tr"]], on=["d", "code"], how="left")
    k = lambda c: b.groupby("d")[c].rank(pct=True).fillna(.5)
    dn = k("beta") + 1 - k("r21"); up = k("hi52") + k("mom12_1") + 1 - k("beta"); lo = b["mkt_tr"] < 0
    S = {"사람이 쓴 국면 규칙": np.where(lo, dn / 2, up / 3), "국면 뒤집기": np.where(lo, up / 3, dn / 2), "늘 상승장 규칙": up, "늘 하락장 규칙": dn, "52주 고점": k("hi52"), "60일 저변동": -k("vol60")}
    rows = []
    for lab, s in S.items():
        met, r, _ = go(b[KEY].assign(p=np.asarray(s))); rows.append(row(lab, met, r, rc))
    sv(pd.DataFrame(rows), "5_D_사람규칙.csv")

if job == "F":
    b = C0.merge(BF[["d", "code", "liq20", "mcap"]], on=["d", "code"], how="left")
    rows = []
    Rr = mk["R"].astype("float64").fillna(0.0)
    for c, nm in (("liq20", "거래대금"), ("mcap", "시가총액")):
        q = b.groupby("d")[c].rank(pct=True)
        for lab, m in (("큰 절반", q > .5), ("작은 절반", q <= .5), ("상위 100개", b.groupby("d")[c].rank(ascending=False) <= 100)):
            s = b[m]
            W = {t: pd.Series(1 / len(g), index=g["code"].values) for t, g in s.groupby("d")}
            e2 = E.backtest(Rr, mk["rf"], W, cost=mk["cost"], end=mk["U"].index[-1])["ret"]
            met, r, _ = go(s[KEY + ["p"]], ew=e2)
            x, t = nw(mon(r) - mon(e2.reindex(r.index).fillna(0)))
            rows.append({"구간": f"{nm} {lab}", "연수익": met["연수익(CAGR)"], "낙폭": met["최대낙폭"], "그 구간 동일가중 연": (1 + e2).prod() ** (252 / len(e2)) - 1, "알파": met["동일가중 대비 알파"], "알파 t": met["동일가중 대비 t"], "뒤 t": met["뒤 동일가중 대비 t"], "초과 연": x * 12, "초과 t": t})
    sv(pd.DataFrame(rows), "5_F_크기별.csv")
    _, rc, W = go(C0)
    ds = mk["R"].index; prev, out = set(), []
    amt = T.amount(mk).rolling(20).mean()
    for d in sorted(W):
        i = ds.searchsorted(d) + 1
        if i >= len(ds): break
        new = [c for c in W[d].index if c not in prev]; prev = set(W[d].index)
        lim = .145 if ds[i] < pd.Timestamp("2015-06-15") else .295
        r1 = mk["R"].iloc[i].reindex(new)
        out.append({"d": d, "산 종목": len(new), "상한가": int((r1 >= lim).sum()), "보유": len(W[d]), "거래대금 중앙": amt.loc[:d].iloc[-1].reindex(W[d].index).median(), "거래대금 하위10%": amt.loc[:d].iloc[-1].reindex(W[d].index).quantile(.1)})
    o = pd.DataFrame(out); print(o[["산 종목", "상한가"]].sum(), o["보유"].mean())
    o["해"] = o["d"].dt.year; sv(o.groupby("해")[["산 종목", "상한가", "보유", "거래대금 중앙", "거래대금 하위10%"]].agg({"산 종목": "sum", "상한가": "sum", "보유": "mean", "거래대금 중앙": "median", "거래대금 하위10%": "median"}).reset_index(), "5_F_거래여건.csv")

if job == "H":
    ds = mk["C"].index; mm = CB.month_points(C0); rows = []
    W0, WS = CB.weights_from(mm, q=.1, buffer=.3)
    for k in (0, 5, 10, 15):
        sh = lambda W: {ds[ds.searchsorted(d) + k]: w for d, w in W.items() if ds.searchsorted(d) + k < len(ds) - 1}
        met, res = CB.evaluate(mk, sh(W0), sh(WS), EW, name, "x")
        rows.append({"시장": name, **row(f"{k // 5}주 늦게", met, res["ret"])})
    sv(pd.DataFrame(rows), f"5_H_늦게매매_{name}.csv")

if job == "P":
    import torch
    th = torch.set_num_threads; torch.set_num_threads = lambda n: th(2)
    i = int(sys.argv[3]); o = np.random.default_rng; np.random.default_rng = lambda s=None: o(1000 + i if s == 123 else s)
    pr, _ = A.wf_mlp(mk, T.feats_for(name), tag=f"chk_placebo{i}", mkt=True, target="yd", mkt_shuffle=True)
    met, r, _ = go(A.restrict(pr, C0)); print("위약", i, round(met["연수익(CAGR)"], 4), round(met["동일가중 대비 알파"], 4), round(met["동일가중 대비 t"], 2), round(met["월 IC"], 4))
    pd.DataFrame([row(f"위약 {i}", met, r)]).to_csv(A.WORK / f"chk_placebo{i}.csv", index=False, encoding="utf-8-sig")
