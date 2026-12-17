# -*- coding: utf-8 -*-
"""신호·백테스트·지표 (데이터 로드는 step1_data.py, 결과 저장은 각 step 파일)."""
from math import gcd
from functools import reduce
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CODES = ["005930", "000660"]
NAME = {"005930": "삼성전자", "000660": "SK하이닉스"}
TRAIN_END = "2021-12-31"      # 학습 구간 2010-2021, 검증(표본 밖) 2022-01~
COMM = 0.0001                 # 선물 수수료 한쪽 0.01%(가정), 거래세 없음
SPOT_COST = 0.0025            # 현물 공매도 왕복 0.25%(원 규칙 가정: 매도세 0.18~0.20% + 수수료·대차)

def load_data():
    return pd.read_pickle(HERE / "results" / "data.pkl")

def monthly_tick(fm):
    """월별로 그 달 최근월물 OHLC 가격들의 최대공약수 = 호가 단위 추정(가정이 아니라 데이터에서 직접)."""
    px = fm[["TDD_OPNPRC", "TDD_HGPRC", "TDD_LWPRC", "TDD_CLSPRC"]].round().astype("int64")
    g = px.groupby(fm.index.to_period("M")).apply(lambda x: reduce(gcd, x.values.ravel().tolist()))
    return g

def build_panel(data):
    """한국 거래일 × 종목: 선물 장중수익·갭·추정 호가 비용, 현물 장중수익, 전날 밤 미국 수익."""
    us = data["us_px"][["SOXX", "SPY"]].dropna()
    usr = us.pct_change(fill_method=None).dropna()
    usr.columns = ["soxx", "spy"]
    usr["soxx_x"] = usr["soxx"] - usr["spy"]
    # 확장 창 분위(그 전날까지) — 원 규칙과 같게 250일 뒤부터
    for qv in [0.7, 0.8, 0.9]:
        usr[f"q{int(qv*100)}"] = usr["soxx"].expanding(250).quantile(qv).shift(1)
        usr[f"qx{int(qv*100)}"] = usr["soxx_x"].expanding(250).quantile(qv).shift(1)
    k = data["k200f"]
    kint = (k.TDD_CLSPRC / k.TDD_OPNPRC - 1).rename("k200_intra")
    ks = data["macro"].query("티커=='^KS11'").set_index("날짜")["종가"].astype(float).sort_index()
    ks_above200 = (ks > ks.rolling(200).mean()).shift(1).rename("kospi_above200")   # 전날 종가 기준
    rows = []
    for code in CODES:
        fm = data[f"fut_{code}"].copy()
        tick = monthly_tick(fm)
        df = pd.DataFrame(index=fm.index)
        df["code"] = code
        df["f_intra"] = fm.TDD_CLSPRC / fm.TDD_OPNPRC - 1
        df["f_gap"] = fm.TDD_OPNPRC / fm["전일종가_같은월물"] - 1
        df.loc[df["f_gap"].abs() > 0.3, "f_gap"] = np.nan          # 2018-05-04 삼성전자 액면분할(50:1) 날 같은 월물 전일종가가 분할 전 값
        # 선물 1단계 가격제한(±10%) 근처에서 시작한 날은 시가가 자유 가격이 아님(2026-07-31 현물 갭 +24~28%, 선물 시가 +10%에 묶임) → 데이터 규칙으로 제외
        df["limit_open"] = df["f_gap"].abs() >= 0.095
        df["tick"] = tick.reindex(fm.index.to_period("M")).values
        df["f_cost"] = df["tick"] / fm.TDD_OPNPRC + 2 * COMM          # 왕복: 시가·종가 각 반 호가 + 수수료 양쪽
        df["f_vol"] = fm.ACC_TRDVOL
        df["월물"] = fm["월물"]
        sp = data["spot"][code]
        df["s_intra"] = (sp.c / sp.o - 1).reindex(df.index)
        df["s_gap"] = (sp.o / sp.c.shift(1) - 1).reindex(df.index)
        # 변동성: 그 전날까지 20일 선물 장중수익 표준편차, 확장 창 상위 1/3 여부
        v20 = df["f_intra"].rolling(20).std().shift(1)
        df["vol20"] = v20
        df["vol_hi"] = v20 > v20.expanding(250).quantile(2 / 3).shift(1)
        rows.append(df)
    p = pd.concat(rows).reset_index().rename(columns={"BAS_DD": "date", "index": "date"})
    p = p.sort_values("date")
    # 전날 밤 미국: 한국 날짜보다 '앞선' 마지막 미국 거래일
    u = usr.reset_index().rename(columns={"날짜": "us_date"}).sort_values("us_date")
    p = pd.merge_asof(p, u, left_on="date", right_on="us_date", allow_exact_matches=False)
    p["stale_days"] = (p["date"] - p["us_date"]).dt.days
    p = p.merge(kint, left_on="date", right_index=True, how="left").merge(ks_above200, left_on="date", right_index=True, how="left")
    # 만기일(둘째 목요일) 표시
    d = p["date"]
    p["expiry"] = (d.dt.weekday == 3) & ((d.dt.day - 1) // 7 == 1)
    # 미국 자료 끝(2026-11-17) 뒤 날짜와 미국 자료가 5일 넘게 오래된 날 제외
    p = p[(p["date"] <= usr.index.max() + pd.Timedelta(days=1)) & (p["stale_days"] <= 5)].dropna(subset=["q80", "f_intra"])
    return p.reset_index(drop=True)

def run(p, cfg):
    """cfg: dict. 반환 = 일별 포트폴리오 수익(Series, 거래 없는 날 0), 매매 표(DataFrame)."""
    qv = cfg.get("q", 80)
    sig = p["soxx_x"] > p[f"qx{qv}"] if cfg.get("excess") else p["soxx"] > p[f"q{qv}"]
    sig = sig & ~p["limit_open"].fillna(False).astype(bool)
    if cfg.get("gap_up"):
        sig = sig & (p["f_gap"] > 0)
    if cfg.get("no_expiry"):
        sig = sig & ~p["expiry"]
    if cfg.get("vol_hi"):
        sig = sig & p["vol_hi"].fillna(False).astype(bool)
    reg = cfg.get("regime")
    if reg == "above":
        sig = sig & (p["kospi_above200"] == True)
    elif reg == "below":
        sig = sig & (p["kospi_above200"] == False)
    codes = cfg.get("codes", CODES)
    sig = sig & p["code"].isin(codes)
    inst = cfg.get("inst", "fut")
    intra = p["f_intra"] if inst == "fut" else p["s_intra"]
    cost = p["f_cost"] if inst == "fut" else pd.Series(SPOT_COST, index=p.index)
    cost = cost * cfg.get("cost_mult", 1.0)
    w = pd.Series(1.0, index=p.index)
    if cfg.get("size"):   # 크기 비례 금액: SOXX 수익 / 기준선, 1~2배로 자름
        w = (p["soxx"] / p[f"q{qv}"]).clip(1, 2)
    if inst == "spot":
        sig = sig & p["s_intra"].notna()
    t = p.loc[sig, ["date", "code", "soxx", "f_gap", "k200_intra"]].copy()
    t["w"] = w[sig]
    t["gross"] = -intra[sig] * t["w"]
    t["cost"] = cost[sig] * t["w"]
    if cfg.get("hedge"):   # 코스피200 선물 매수로 시장 장중 움직임 상쇄(베타 1 가정, 헤지 비용 0.005% 왕복)
        t["gross"] = t["gross"] + t["k200_intra"].fillna(0) * t["w"]
        t["cost"] = t["cost"] + 0.00005 * t["w"]
    t["net"] = t["gross"] - t["cost"]
    # 포트폴리오: 그날 신호 종목을 같은 금액(종목 수 = 대상 종목 수로 나눔 → 자본 1 기준)
    n = len(codes)
    all_days = pd.Index(sorted(p["date"].unique()))
    daily = (t.groupby("date")["net"].sum() / n).reindex(all_days, fill_value=0.0)
    gross_d = (t.groupby("date")["gross"].sum() / n).reindex(all_days, fill_value=0.0)
    return daily, gross_d, t

def metrics(r, t=None, label=""):
    r = r.dropna()
    yrs = len(r) / 252
    nav = (1 + r).cumprod()
    cagr = nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    out = {"구간": label, "연수익": cagr, "변동성": vol, "샤프": sh, "최대낙폭": mdd, "일수": len(r)}
    if t is not None and len(t):
        tt = t[(t.date >= r.index.min()) & (t.date <= r.index.max())]
        out["매매수"] = len(tt)
        out["1회평균_비용후"] = tt["net"].mean()
        out["1회평균_비용전"] = tt["gross"].mean()
        out["t_비용후"] = tt["net"].mean() / tt["net"].std() * np.sqrt(len(tt)) if len(tt) > 2 else np.nan
        out["승률"] = (tt["net"] > 0).mean()
        out["회전율_연"] = len(tt.date.unique()) * 2 / yrs   # 하루 진입·청산 = 자본 2배 회전
        out["평균비용"] = tt["cost"].mean()
    return out

def split(r, t):
    tr = r[:TRAIN_END]; te = r[pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1):]
    return metrics(tr, t, "학습 2010-2021"), metrics(te, t, "검증 2022-2026"), metrics(r, t, "전체")

def deflated_sharpe(r, sr_trials_daily, n_trials):
    """Bailey·López de Prado 디플레이티드 샤프. 반환: (확률 DSR, 깎인 기준 SR0 연율, 깎은 샤프 = 샤프 - SR0)."""
    r = r.dropna(); T = len(r)
    sr = r.mean() / r.std()
    g3 = stats.skew(r); g4 = stats.kurtosis(r, fisher=False)
    v = np.var(sr_trials_daily, ddof=1) if len(sr_trials_daily) > 1 else 0.0
    em = 0.5772156649
    N = max(n_trials, 2)
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return stats.norm.cdf(z), sr0 * np.sqrt(252), (sr - sr0) * np.sqrt(252)
