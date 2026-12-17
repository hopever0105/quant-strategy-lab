# -*- coding: utf-8 -*-
"""신호·백테스트·지표. 데이터는 step1_data.py 가 results/panel.pkl 로 저장."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
from scipy import stats
NAME = {"091160": "KODEX 반도체", "091230": "TIGER 반도체"}
TRAIN_END = "2021-12-31"      # 학습 2014-2021, 검증(표본 밖) 2022-01~
COSTS = (0.0010, 0.0015)      # 왕복 비용 0.10%·0.15% (본 항목 지정)
SEL_COST = 0.0010             # 보완 때 점수 비교에 쓰는 비용

def load_panel():
    return pd.read_pickle(HERE / "results" / "panel.pkl")

def signal(p, cfg):
    """cfg: thr(확률 백분위 기준, 기본 0.8), vol(None|'3rd'|'half'|'quarter'), vw(변동성 창 10·20·40, 기본 20),
    size(True면 확률 비례 금액 0.5~1), up200(True면 SOXX 200일선 위일 때만)"""
    sig = p["pct"] > cfg.get("thr", 0.8)
    v = cfg.get("vol")
    if v:
        sig = sig & p[f"hi{cfg.get('vw', 20)}_{v}"].fillna(False).astype(bool)
    if cfg.get("up200"):
        sig = sig & (p["soxx_up200"] > 0.5)
    if cfg.get("size"):
        thr = cfg.get("thr", 0.8)
        w = np.clip(0.5 + 0.5 * (p["pct"] - thr) / (1 - thr), 0.5, 1.0)   # 기준선 0.5 → 맨 위 1.0 (기본 thr 0.8이면 3-3과 같은 0.5+2.5(p-0.8))
    else:
        w = pd.Series(1.0, index=p.index)
    return sig, w

def run(p, cfg, code="091160", cost=SEL_COST):
    """반환: 일별 수익(거래 없는 날 0), 매매표(date, gross, w, net)"""
    d = p[p.code == code].reset_index(drop=True)
    sig, w = signal(d, cfg)
    gross = d["intra"] * w
    net = np.where(sig, gross - cost * w, 0.0)
    daily = pd.Series(net, index=d["date"])
    t = pd.DataFrame({"date": d["date"][sig], "gross": gross[sig], "w": w[sig], "net": (gross - cost * w)[sig]})
    return daily, t

def metrics(r, t=None, label=""):
    r = r.dropna(); yrs = len(r) / 252
    nav = (1 + r).cumprod()
    cagr = nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(252); sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    out = {"구간": label, "연수익": cagr, "변동성": vol, "샤프": sh, "최대낙폭": mdd, "일수": len(r)}
    if t is not None:
        tt = t[(t.date >= r.index.min()) & (t.date <= r.index.max())]
        out["매매수"] = len(tt)
        if len(tt):
            out["1회평균_비용후"] = tt["net"].mean(); out["1회평균_비용전"] = tt["gross"].mean()
            out["t_비용후"] = tt["net"].mean() / tt["net"].std() * np.sqrt(len(tt)) if len(tt) > 2 and tt["net"].std() > 0 else np.nan
            out["t_비용전"] = tt["gross"].mean() / tt["gross"].std() * np.sqrt(len(tt)) if len(tt) > 2 and tt["gross"].std() > 0 else np.nan
            out["승률"] = (tt["net"] > 0).mean()
            out["회전율_연"] = len(tt) * 2 / yrs
    return out

def split(r, t):
    tr = r[:TRAIN_END]; te = r[pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1):]
    return metrics(tr, t, "학습 2014-2021"), metrics(te, t, "검증 2022-2026"), metrics(r, t, "전체")

def deflated_sharpe(r, sr_trials_daily, n_trials):
    """Bailey·López de Prado 디플레이티드 샤프(1-19 semi_reversal_futures/lib.py 와 같은 식). 반환: (확률, 깎는 기준 SR0 연율, 깎은 샤프 = 샤프 - SR0)."""
    r = r.dropna(); T = len(r)
    sr = r.mean() / r.std()
    g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False)
    v = np.var(sr_trials_daily, ddof=1) if len(sr_trials_daily) > 1 else 0.0
    em = 0.5772156649; N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return stats.norm.cdf(z), sr0 * np.sqrt(252), (sr - sr0) * np.sqrt(252)
