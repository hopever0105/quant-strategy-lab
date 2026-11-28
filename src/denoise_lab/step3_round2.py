# -*- coding: utf-8 -*-
"""3회차(보완 2): 남은 후보 '칼만 잡음 되돌림 n일 평균'을 실제로 쓸 수 있는 꼴로 시험

신호(날짜 t 종가까지): 잡음 = (로그 종가 − 로그 칼만 정제가) / 20일 수익 표준편차, 알파 = −잡음 의 n일 평균
대조군: −5일 수익/변동성 5일 평균, −1일 수익/변동성 5일 평균
꼴
- 롱숏: 상위 q − 하위 q (두 다리 비용)
- 롱온리: 상위 q − 유니버스 동일가중 (한 다리 비용, 한국 공매도 제약 반영)
강건성: 앞/뒤 절반(2013-01-01), 2025년 제외, 비용 2배, lam 0.01·0.1, 평균 창 3·5·10, q 10%·20%, −5일 반전 5일 평균에 대한 잔차
출력: results/3_*.csv, work/xs3_*.pkl(일별 시계열)
"""
import sys
import time

import numpy as np
import pandas as pd

import dn_lib as L
resid = L.resid

sys.stdout.reconfigure(encoding="utf-8")
B, E = L.B, L.E
t0 = time.time()
SPLIT = pd.Timestamp("2013-01-01")


def xs2(mk, alpha, q=0.1, delay=1):
    """반환: 일별 롱숏, 일별 상위−유니버스, 상위 회전율, 하위 회전율, IC"""
    U = mk["U"]
    a = alpha.reindex_like(U).where(U)
    fwd = mk["R"].reindex_like(U).astype("float64").shift(-(delay + 1))
    rk = a.rank(axis=1, pct=True)
    cnt = a.notna().sum(axis=1)
    top, bot = rk > 1 - q, rk <= q
    f = fwd.where(a.notna())
    ls = f.where(top).mean(axis=1) - f.where(bot).mean(axis=1)
    lo = f.where(top).mean(axis=1) - f.mean(axis=1)
    ic = rk.corrwith(f.rank(axis=1, pct=True), axis=1)
    ok = (cnt >= 50) & ls.notna()
    tt, bb = top.astype(float), bot.astype(float)
    tv_t = (tt.diff().abs().sum(axis=1) / tt.sum(axis=1).replace(0, np.nan) / 2)
    tv_b = (bb.diff().abs().sum(axis=1) / bb.sum(axis=1).replace(0, np.nan) / 2)
    return pd.DataFrame({"ls": ls, "lo": lo, "tv_t": tv_t, "tv_b": tv_b, "ic": ic})[ok]


def summ(df, cost, mult=1.0, start=None, end=None, drop_year=None):
    d = df
    if start is not None:
        d = d[d.index >= start]
    if end is not None:
        d = d[d.index < end]
    if drop_year is not None:
        d = d[d.index.year != drop_year]
    c = cost * mult
    ls_n = d["ls"] - (d["tv_t"] + d["tv_b"]) * 2 * c       # 다리마다 사고팔기(회전율×2) × 편도
    lo_n = d["lo"] - d["tv_t"] * 2 * c
    out = {}
    for k, s, n in [("롱숏", d["ls"], ls_n), ("롱온리(상위−동일가중)", d["lo"], lo_n)]:
        out[f"{k} 일평균 bp"] = s.mean() * 1e4
        out[f"{k} t"] = s.mean() / s.std() * np.sqrt(len(s))
        out[f"{k} 비용 뒤 연율"] = n.mean() * 252
        out[f"{k} 비용 뒤 샤프"] = n.mean() / n.std() * np.sqrt(252)
        out[f"{k} 비용 뒤 t"] = n.mean() / n.std() * np.sqrt(len(n))
    out["상위 하루 회전율"] = d["tv_t"].mean()
    out["IC t"] = d["ic"].mean() / d["ic"].std() * np.sqrt(len(d))
    out["일수"] = len(d)
    return out


if __name__ == "__main__":
    rows, rows_r = [], []
    for name in ["KR", "US"]:
        mk = L.market(name)
        cost = mk["cost"]
        U = mk["U"]
        LC = np.log(mk["C"].ffill().astype("float64"))
        vol = mk["R"].astype("float64").rolling(20, min_periods=15).std()
        noise = {}
        for lam in [0.01, 0.1]:
            P = L.denoised(mk, "kalman", lam=lam)
            noise[lam] = -(LC - np.log(P.astype("float64"))) / vol
        rev5 = -(LC - LC.shift(5)) / (vol * np.sqrt(5))
        rev1 = -(LC - LC.shift(1)) / vol
        sigs = {}
        for lam in [0.01, 0.1]:
            for w in [3, 5, 10]:
                sigs[f"칼만 잡음 lam{lam} {w}일 평균"] = noise[lam].rolling(w, min_periods=w).mean()
        sigs["−5일 반전 5일 평균"] = rev5.rolling(5, min_periods=5).mean()
        sigs["−1일 반전 5일 평균"] = rev1.rolling(5, min_periods=5).mean()
        m = U & sigs["칼만 잡음 lam0.1 5일 평균"].notna() & sigs["−5일 반전 5일 평균"].notna()
        sigs["칼만 잡음 lam0.1 5일 평균 중 −5일 반전으로 설명 안 되는 부분"] = resid(sigs["칼만 잡음 lam0.1 5일 평균"], sigs["−5일 반전 5일 평균"], m)
        for k, a in sigs.items():
            for q in [0.1, 0.2]:
                if q == 0.2 and "lam0.1 5일" not in k and "반전 5일" not in k:
                    continue
                df = xs2(mk, a, q=q)
                if q == 0.1:
                    pd.to_pickle(df, L.WORK / f"xs3_{name}_{k.replace(' ', '_').replace('−', 'm')}.pkl")
                base = dict(시장=name, 신호=k, 상위비율=q)
                for lab, kw in [("전체", {}), ("앞(~2012)", dict(end=SPLIT)), ("뒤(2013~)", dict(start=SPLIT)),
                                ("2025년 제외", dict(drop_year=2025)), ("비용 2배", dict(mult=2.0)), ("비용 0", dict(mult=0.0))]:
                    if lab != "전체" and not (q == 0.1 and ("lam0.1 5일" in k or "lam0.01 5일" in k or "반전 5일" in k)):
                        continue
                    s = summ(df, cost, **kw)
                    s.update(base); s["구간"] = lab
                    rows.append(s)
            print(name, k, round(time.time() - t0), flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(L.OUT / "3_잡음되돌림_후보.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 50)
    show = ["시장", "신호", "상위비율", "구간", "롱숏 일평균 bp", "롱숏 t", "롱숏 비용 뒤 연율", "롱숏 비용 뒤 샤프",
            "롱온리(상위−동일가중) 일평균 bp", "롱온리(상위−동일가중) t", "롱온리(상위−동일가중) 비용 뒤 연율", "롱온리(상위−동일가중) 비용 뒤 t", "상위 하루 회전율"]
    print(R[show].round(3).to_string())
    print("총", round(time.time() - t0), "초")
