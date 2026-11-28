# -*- coding: utf-8 -*-
"""③ 마법공식에 잡음 제거 가격 넣기 (한국)

마법공식 신호에서 가격이 들어가는 곳은 '가치' 쪽 분모뿐이다.
- B 원조판 근사: 이익수익률 EY = 영업이익 / (시가총액 + 장기차입금), 시가총액 = 4월 말 시총 × (월말 가격 / 4월 말 가격)
- C KRX판: E/P = EPS / 주가 (4월 말 값을 월말 가격 비율로 갱신)
→ 월말 가격을 정제 가격(그날까지 값만 쓴 칼만·5일 중앙값)으로 바꿔 시가총액·E/P 를 다시 계산하고 순위를 다시 매긴다.
수익 계산은 실제 월말 가격 그대로. 나머지(유니버스·필터·30종목·12개월 보유·편도 0.15%)는 magic_formula/s1_kr_base.py 와 같다.
데이터: magic_formula/work/kr_scored.pkl(점수 패널), kr_daily.pkl(ohlc_panel.load() 결과 캐시), kr_monthly.pkl
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MF = HERE.parent / "magic_formula"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(m)
    return m


MFD = _load("mf_data", MF / "data.py")
MFE = _load("mf_engine", MF / "engine.py")
import dn_lib as L   # noqa: E402

N, COST = 30, 0.0015
STARTS = {"B": "2014-05-31", "C": "2002-05-31"}


def month_price_dn(method, **kw):
    fn = L.WORK / f"mf_pm_{method}{''.join(f'_{k}{v}' for k, v in kw.items())}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    d = MFD.kr_prices()
    mk = {"C": d["c"], "name": "KRMF"}
    if method == "kalman":
        P = L.kalman(mk, **kw)
    elif method.startswith("med"):
        P = L.med(mk, int(method[3:]))
    else:
        raise ValueError(method)
    M = MFD.kr_monthly()
    pm_dn = P.reindex(M["me"]).astype("float64")
    pd.to_pickle(pm_dn, fn)
    return pm_dn


def rescore(S0, pm, pm_dn):
    """월말 가격 대신 정제 가격으로 시가총액·E/P 를 바꾼 뒤 B·C 점수 다시 계산"""
    S = S0.copy()
    key = pd.MultiIndex.from_arrays([S["date"], S["code"]])
    a = pm.stack().reindex(key).values
    b = pm_dn.stack().reindex(key).values
    ratio = np.where(np.isfinite(b) & np.isfinite(a) & (a > 0), b / a, 1.0)
    S["mcap"] = S["mcap"] * ratio
    S["krx_ep"] = S["krx_ep"] / ratio
    S = MFD.add_magic(S.drop(columns=[c for c in ["PER", "ROA", "EY", "ROC", "KEP", "KROE", "score_A", "score_B", "score_C"] if c in S]))
    b_ = S[(S["op"] > 0) & (S["EY"] > 0) & (S["EY"] <= 1) & (S["ROC"] > 0)].copy()
    S.loc[b_.index, "score_B"] = b_.groupby("date", group_keys=False).apply(lambda g: MFE.magic_rank(g, "EY", "ROC"))
    c_ = S[(S["KEP"] > 0) & (S["KEP"] <= 1) & (S["KROE"] > 0) & (S["KROE"] <= 1)].copy()
    S.loc[c_.index, "score_C"] = c_.groupby("date", group_keys=False).apply(lambda g: MFE.magic_rank(g, "KEP", "KROE"))
    return S, float(np.mean(np.abs(ratio - 1)))


def run_all(methods=(("raw", {}), ("med5", {}), ("kalman", {"lam": 0.1}))):
    M = MFD.kr_monthly()
    R = M["r"]
    me = M["me"]
    rf = MFD.kr_rf_monthly(me)
    kospi = MFD.kr_kospi_monthly(me)
    S0 = pd.read_pickle(MF / "work" / "kr_scored.pkl")     # 이미 시총 하위 20% 를 뺀 패널
    rows, rets, sels = [], {}, {}
    for meth, kw in methods:
        if meth == "raw":
            S, chg = S0, 0.0
        else:
            S, chg = rescore(S0, M["pm"], month_price_dn(meth, **kw))
        for k in ["B", "C"]:
            sel = MFE.select(S, f"score_{k}", n=N)
            out = MFE.run(sel, R, cost_oneway=COST)
            out = out[out.index >= STARTS[k]]
            st = MFE.stats(out["net"], rf, kospi, None, out["turn"])
            st.update({"판": k, "방법": meth, "평균 |시총 조정|": chg})
            rows.append(st)
            rets[(k, meth)] = out["net"]
            sels[(k, meth)] = sel
    # 원래 가격 대비 차이, 종목 겹침
    for r in rows:
        k, meth = r["판"], r["방법"]
        if meth == "raw":
            continue
        d = (rets[(k, meth)] - rets[(k, "raw")]).dropna()
        coef, t = MFE.nw_t(d.values, lags=6)
        r["원래 대비 월차이(연)"] = coef[0] * 12
        r["원래 대비 t"] = t[0]
        ov = [len(set(sels[(k, meth)][m]) & set(sels[(k, "raw")].get(m, []))) / N for m in sels[(k, meth)]]
        r["종목 겹침(평균)"] = float(np.mean(ov))
    return pd.DataFrame(rows), rets
