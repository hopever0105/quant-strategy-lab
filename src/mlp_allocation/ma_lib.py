# -*- coding: utf-8 -*-
"""
MLP 자산배분 보완 공용 함수
- 원본: 06_퀀트공부/딥러닝/01_딥러닝기초.py [추가 전략 1-2] 셀 (특성·MLP·규칙). 원본은 수정하지 않고 여기로 옮겨 나눔.
- 나눔: 데이터 로드(load_*) / 특성(build_panel) / 예측(walk_forward) / 점수·비중(scores, w_*) / 백테스트(port) / 성과(perf, alpha, ff_reg)
- 같은 입력이면 같은 결과: 시드 고정, 예측은 work/*.pkl 에 저장해 다시 쓰기
실매매 없음(포트폴리오용 검증).
"""
import os
import random
import urllib.parse
import warnings

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
CH = os.path.join(BASE, "charts")
WORK = os.path.join(BASE, "work")
for _d in (RES, CH, WORK):
    os.makedirs(_d, exist_ok=True)

ENV_PATH = os.path.join(os.environ.get("QUANT_HOME", "quant"), ".env")
OLD13 = os.path.join(os.environ.get("DL_RESULTS_HOME", "dl_results"), "추가1-3_앙상블_2005년부터")

ASSETS = ["SPY", "IEV", "EWJ", "EEM", "TLT", "IEF", "IYR", "RWX", "GLD", "DBC"]
MACRO = {"DGS10": "미국채10년", "T10Y2Y": "장단기금리차", "BAA10Y": "신용가산금리", "VIXCLS": "VIX", "DTWEXBGS": "달러지수"}
FEATS = ["ret1", "ret3", "ret6", "ret12", "vol3", "ma10_gap"]
XBASE = FEATS + [f + "_rank" for f in FEATS]
SEED = 42

_engine = None


def engine():
    global _engine
    if _engine is None:
        load_dotenv(dotenv_path=ENV_PATH)
        u = os.getenv("DB_USER", "")
        p = urllib.parse.quote_plus(os.getenv("DB_PASSWORD", ""))
        h = os.getenv("DB_HOST", "localhost")
        po = os.getenv("DB_PORT", "3306")
        n = os.getenv("DB_NAME", "")
        _engine = create_engine(f"mysql+pymysql://{u}:{p}@{h}:{po}/{n}?charset=utf8mb4", pool_pre_ping=True)
    return _engine


def sql(q):
    with engine().connect() as c:
        return pd.read_sql(text(q), c)


def month_end(df):
    try:
        return df.resample("ME").last()
    except ValueError:
        return df.resample("M").last()


# ---------------------------------------------------------------- 데이터
def load_px():
    """sample_etf 일별 수정종가 (Date, 10개 ETF)"""
    cache = os.path.join(WORK, "px.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    raw = sql("SELECT * FROM sample_etf")
    raw["Date"] = pd.to_datetime(raw["Date"])
    px = raw.set_index("Date").sort_index()[ASSETS].astype(float)
    px.to_pickle(cache)
    return px


SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


def load_px_sector():
    """표본 밖 자산군: 미국 섹터 SPDR ETF 9개 수정종가 (us_price, 1998-12-22~). 2026-10-13 까지로 자름(sample_etf 와 같은 끝)"""
    cache = os.path.join(WORK, "px_sector.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    q = "SELECT 날짜, 티커, 수정종가 FROM us_price WHERE 티커 IN (" + ", ".join(repr(t) for t in SECTORS) + ")"
    d = sql(q)
    d["날짜"] = pd.to_datetime(d["날짜"])
    px = d.pivot_table(index="날짜", columns="티커", values="수정종가").sort_index()[SECTORS].astype(float)
    px = px[px.index <= "2026-10-13"]
    px.index.name = "Date"
    px.to_pickle(cache)
    return px


def load_macro_daily(ids):
    import hashlib
    key = "_".join(sorted(ids))
    cache = os.path.join(WORK, f"macro_{hashlib.md5(key.encode('utf-8')).hexdigest()[:10]}.pkl")
    q = f"SELECT 지표ID, 날짜, 값 FROM macro_series WHERE 지표ID IN ({', '.join(repr(k) for k in ids)})"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    m = sql(q)
    m["날짜"] = pd.to_datetime(m["날짜"])
    m["값"] = pd.to_numeric(m["값"], errors="coerce")
    d = m.pivot_table(index="날짜", columns="지표ID", values="값").sort_index()
    d.to_pickle(cache)
    return d


def month_index(px):
    """월말 거래일 목록 (마지막 달이 끝나지 않았으면 제외) - 원본 1-2 셀과 같은 방식"""
    pm = month_end(px)
    if (pm.index[-1] - px.index.max()).days > 5:
        pm = pm.iloc[:-1]
    return pm


# ---------------------------------------------------------------- 특성 패널 (원본 1-2 셀과 같음)
def to_long(df, name):
    s = df.copy()
    s.index.name = "date"
    s.columns.name = None
    return s.reset_index().melt(id_vars="date", var_name="asset", value_name=name).set_index(["date", "asset"])[name]


def build_panel(px, fwd_m, assets=None):
    """특성(월말 기준) + 정답(fwd_m: 월말 날짜 x 자산의 다음 보유기간 수익률)"""
    pm = month_index(px)
    rd = px.pct_change(fill_method=None)
    feat = {
        "ret1": pm.pct_change(1, fill_method=None),
        "ret3": pm.pct_change(3, fill_method=None),
        "ret6": pm.pct_change(6, fill_method=None),
        "ret12": pm.pct_change(12, fill_method=None),
        "vol3": month_end(rd.rolling(63, min_periods=50).std() * np.sqrt(252)).reindex(pm.index),
        "ma10_gap": pm / pm.rolling(10).mean() - 1,
    }
    panel = pd.concat([to_long(v, k) for k, v in feat.items()] + [to_long(fwd_m.reindex(pm.index), "fwd")], axis=1)
    panel = panel.dropna(subset=FEATS).sort_index()
    panel = panel[panel.groupby(level="date")["ret1"].transform("count") >= 5]
    for f in FEATS:
        panel[f + "_rank"] = panel.groupby(level="date")[f].rank(pct=True) - 0.5
    panel["target"] = panel["fwd"] - panel.groupby(level="date")["fwd"].transform("mean")
    panel["target_rank"] = panel.groupby(level="date")["fwd"].rank(pct=True) - 0.5
    # 거시 특성 (원본 1-2 셀과 같음)
    md = load_macro_daily(list(MACRO)).ffill()
    mm = month_end(md).reindex(pm.index).ffill()
    mac = pd.DataFrame(index=pm.index)
    mac["m_DGS10"] = mm.get("DGS10")
    mac["m_DGS10_chg3"] = mm.get("DGS10").diff(3)
    mac["m_T10Y2Y"] = mm.get("T10Y2Y")
    mac["m_BAA10Y"] = mm.get("BAA10Y")
    mac["m_VIX"] = mm.get("VIXCLS")
    mac["m_USD_chg3"] = np.log(mm.get("DTWEXBGS")).diff(3)
    mac["m_USD_있음"] = mac["m_USD_chg3"].notna().astype(float)
    mac["m_USD_chg3"] = mac["m_USD_chg3"].fillna(0.0)
    mac.index.name = "date"
    panel = panel.join(mac, on="date")
    assets = assets or list(px.columns)
    for a in assets:
        panel["is_" + a] = (panel.index.get_level_values("asset") == a).astype(float)
    return panel, list(mac.columns), ["is_" + a for a in assets]


def fwd_returns(px, delay_days=0):
    """월말 신호 -> 보유 수익률.
    delay_days=0: 원본처럼 월말 종가에 사고 다음 월말 종가까지 (신호 종가 = 체결 종가)
    delay_days=1: 신호 다음 거래일 종가에 사고 다음 달 신호 다음 거래일 종가까지 (미래정보 규칙: 다음 날 진입)"""
    pm = month_index(px)
    dates = px.index
    if delay_days == 0:
        ent = pm
    else:
        pos = dates.searchsorted(pm.index, side="right") + (delay_days - 1)
        ok = pos < len(dates)
        ent = pd.DataFrame(np.nan, index=pm.index, columns=px.columns)
        ent.loc[pm.index[ok]] = px.iloc[pos[ok]].values
    fwd = ent.shift(-1) / ent - 1
    return fwd


# ---------------------------------------------------------------- 모델
_TF = None


def tf_mod():
    global _TF
    if _TF is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        _TF = tf
    return _TF


def fit_predict_mlp(x_tr, y_tr, x_te, seed, hidden=(32, 16), dropout=0.2):
    """원본 1-2 셀과 같은 구조: Dense32 relu - Dropout0.2 - Dense16 relu - Dense1, Adam 1e-3, 조기 종료"""
    tf = tf_mod()
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    layers = [Input(shape=(x_tr.shape[1],)), Dense(hidden[0], activation="relu"), Dropout(dropout)]
    for h in hidden[1:]:
        layers.append(Dense(h, activation="relu"))
    layers.append(Dense(1))
    m = Sequential(layers)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    m.fit(x_tr, y_tr, epochs=100, batch_size=32, validation_split=0.15, verbose=0,
          callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
    return m.predict(x_te, verbose=0).ravel()


def fit_predict_ridge(x_tr, y_tr, x_te, seed=None, alpha=10.0):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha).fit(x_tr, y_tr).predict(x_te)


def walk_forward(panel, cols, tgt, seeds, start_year=2005, kind="mlp", cache_name=None, min_train=200, log=None):
    """매년 1월 재학습(그 전 해까지 정답 있는 표본으로), 그 해 12개월 예측. 시드 평균.
    seeds 가 여러 개면 시드별 예측도 같이 돌려줌 (DataFrame: 열 = 시드)"""
    if cache_name:
        cp = os.path.join(WORK, f"wf_{cache_name}.pkl")
        if os.path.exists(cp):
            return pd.read_pickle(cp)
    from sklearn.preprocessing import StandardScaler
    dates = panel.index.get_level_values("date")
    lab = panel["fwd"].notna().values
    use = panel[cols].notna().all(axis=1).values
    out = []
    for yr in range(start_year, dates.max().year + 1):
        tr = panel[(dates.year < yr) & lab & use]
        te = panel[(dates.year == yr) & use]
        if len(tr) < min_train or len(te) == 0:
            continue
        sc = StandardScaler().fit(tr[cols])
        y_sd = tr[tgt].std()
        xtr, ytr, xte = sc.transform(tr[cols]), tr[tgt].values / y_sd, sc.transform(te[cols])
        cols_s = {}
        for s in seeds:
            if kind == "mlp":
                cols_s[f"s{s}"] = fit_predict_mlp(xtr, ytr, xte, s)
            else:
                cols_s[f"s{s}"] = fit_predict_ridge(xtr, ytr, xte)
        out.append(pd.DataFrame(cols_s, index=te.index))
        if log is not None:
            log.append({"모델": cache_name or kind, "연도": yr, "학습표본": len(tr), "예측표본": len(te)})
    res = pd.concat(out)
    if cache_name:
        res.to_pickle(cp)
    return res


# ---------------------------------------------------------------- 점수·비중
def xs_rank(s):
    """같은 달 안 순위 (-0.5~0.5)"""
    return s.groupby(level="date").rank(pct=True) - 0.5


def w_topk(score, k=3, assets=ASSETS):
    """매달 점수 상위 k 같은 비중 (date x asset)"""
    w = {}
    for d, g in score.dropna().groupby(level="date"):
        top = g.nlargest(k).index.get_level_values("asset")
        w[d] = pd.Series(1.0 / k, index=top)
    return pd.DataFrame(w).T.reindex(columns=assets).fillna(0.0)


def topk_np(S, k=3, tie_split=True, tol=1e-9):
    """S: (달 x 자산) 점수 배열(NaN = 고를 수 없음) -> 같은 모양 비중.
    tie_split=True: 경계(k번째)와 점수가 같은 자산들이 남은 비중을 똑같이 나눔 (순서에 따라 결과가 바뀌지 않게)
    tie_split=False: 원본처럼 앞에 있는 자산 먼저 (pandas nlargest keep='first' 와 같음)"""
    W = np.zeros_like(S, dtype=float)
    for i in range(S.shape[0]):
        row = S[i]
        ok = ~np.isnan(row)
        n = int(ok.sum())
        if n == 0:
            continue
        kk = min(k, n)
        idx = np.where(ok)[0]
        vals = row[idx]
        if not tie_split:
            order = idx[np.argsort(-vals, kind="stable")]
            W[i, order[:kk]] = 1.0 / k
            continue
        thr = np.sort(vals)[::-1][kk - 1]
        above = idx[vals > thr + tol]
        tied = idx[np.abs(vals - thr) <= tol]
        W[i, above] = 1.0 / k
        rest = (kk - len(above)) / k
        W[i, tied] = rest / len(tied)
    return W


def w_topk_tie(score, k=3, assets=ASSETS, tie_split=True):
    """w_topk 의 동점 안전판: 점수 Series(date, asset) -> date x asset 비중"""
    S = score.unstack("asset").reindex(columns=assets)
    W = topk_np(S.values.astype(float), k, tie_split)
    return pd.DataFrame(W, index=S.index, columns=assets)


def w_hold(w1, n=3):
    """매달 산 묶음을 n개월 들고 감 = 최근 n번 고른 것의 평균 (매달 1/n 교체)"""
    return w1.rolling(n, min_periods=1).mean()


def w_ew(index, avail):
    """avail: date x asset bool (그달 특성이 있는 자산)"""
    a = avail.reindex(index).fillna(False).astype(float)
    return a.div(a.sum(axis=1), axis=0).fillna(0.0)


def w_trend(w, pm, months=10):
    """추세 필터: 월말 가격이 10개월 이동평균 아래인 자산의 비중은 현금으로 (Faber 2007 방식)"""
    ok = (pm > pm.rolling(months).mean()).reindex(w.index).reindex(columns=w.columns).fillna(False)
    return w.where(ok, 0.0)


def w_invvol(w, vol):
    """고른 자산 안에서 변동성 역수 비중 (합계는 원래 합계 유지)"""
    v = vol.reindex(w.index).reindex(columns=w.columns)
    sel = (w > 0).astype(float)
    raw = sel / v
    raw = raw.div(raw.sum(axis=1), axis=0).fillna(0.0)
    return raw.mul(w.sum(axis=1), axis=0)


# ---------------------------------------------------------------- 백테스트
def port(w, fwd, cost=0.001, cash_m=None, next_idx=None):
    """월 단위 백테스트.
    w: 월말 날짜 x 자산 목표 비중 (합 1 이하, 나머지는 현금), fwd: 같은 모양 다음 보유기간 수익률
    회전율 = |목표 - (지난달 비중이 가격 변화로 흐트러진 비중)| 합 (현금 포함, 가격 변화로 흐트러진 것을 다시 맞추는 매매까지)
    cash_m: 월말 날짜 -> 그 달 현금 수익률 (없으면 0)
    반환: (비용 차감 월수익률 Series(index = 보유 끝 월말), 월평균 회전율, 회전율 Series)"""
    f = fwd.reindex(w.index)[w.columns]
    has = f.notna().any(axis=1)
    w = w[has]
    f = f[has]
    cash_w = (1 - w.sum(axis=1)).clip(lower=0)
    cr = cash_m.reindex(w.index).fillna(0.0) if cash_m is not None else pd.Series(0.0, index=w.index)
    gross = (w * f.fillna(0.0)).sum(axis=1) + cash_w * cr
    # 지난달 비중이 보유 중 가격 변화로 흐트러진 결과
    prev = w.shift(1)
    prev_cash = cash_w.shift(1)
    grow = prev * (1 + f.shift(1).fillna(0.0))
    grow_cash = prev_cash * (1 + cr.shift(1))
    tot = grow.sum(axis=1) + grow_cash
    drift = grow.div(tot.replace(0, np.nan), axis=0).fillna(0.0)
    turnover = (w - drift).abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    net = gross - turnover * cost
    if next_idx is not None:
        net.index = pd.DatetimeIndex(next_idx.reindex(net.index).values)
        turnover.index = net.index
    return net, float(turnover.mean()), turnover


# ---------------------------------------------------------------- 성과
def perf(r, ppy=12):
    r = pd.Series(r).dropna()
    if len(r) < 2 or r.std() == 0:
        return {"CAGR": np.nan, "변동성": np.nan, "샤프": np.nan, "MDD": np.nan, "누적수익": np.nan, "플러스비율": np.nan, "기간수": len(r)}
    cum = (1 + r).cumprod()
    yrs = len(r) / ppy
    return {"CAGR": float(cum.iloc[-1] ** (1 / yrs) - 1), "변동성": float(r.std() * np.sqrt(ppy)),
            "샤프": float(r.mean() / r.std() * np.sqrt(ppy)), "MDD": float((cum / cum.cummax() - 1).min()),
            "누적수익": float(cum.iloc[-1] - 1), "플러스비율": float((r > 0).mean()), "기간수": int(len(r))}


def diff_t(r, b):
    """월 초과수익(r - b)의 연환산 평균과 t값 (Newey-West 3개월)"""
    import statsmodels.api as sm
    d = (pd.Series(r) - pd.Series(b).reindex(pd.Series(r).index)).dropna()
    if len(d) < 12:
        return np.nan, np.nan
    m = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return float(m.params[0] * 12), float(m.tvalues[0])


def reg_alpha(r, X):
    """r(월) = a + b'X, Newey-West 3. 반환 (연 알파, t, 계수 dict, R2)"""
    import statsmodels.api as sm
    df = pd.concat([pd.Series(r, name="r"), X], axis=1).dropna()
    m = sm.OLS(df["r"].values, sm.add_constant(df[X.columns].values)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    coefs = {c: float(b) for c, b in zip(X.columns, m.params[1:])}
    tvals = {c: float(t) for c, t in zip(X.columns, m.tvalues[1:])}
    return float(m.params[0] * 12), float(m.tvalues[0]), coefs, tvals, float(m.rsquared), int(len(df))


def ff_monthly():
    """Fama-French 일수익률 -> 월 (Mkt-RF, SMB, HML, MOM, RF)"""
    d = load_macro_daily(["FF3_Mkt-RF", "FF3_SMB", "FF3_HML", "MOM_Mom", "FF3_RF"])
    m = month_end((1 + d.fillna(0.0)).cumprod()).pct_change()
    m.columns = [c.replace("FF3_", "").replace("MOM_", "") for c in m.columns]
    last = d.dropna(how="all").index.max()
    return m[m.index <= month_end(pd.Series(0, index=[last])).index[0]]


def yearly(rets):
    out = {}
    for k, r in rets.items():
        r = pd.Series(r).dropna()
        out[k] = (1 + r).groupby(r.index.year).prod() - 1
    t = pd.DataFrame(out)
    t.index.name = "연도"
    return t


def md_table(df, pct_cols=(), digits=3):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for c, v in zip(df.columns, row.values):
            if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool):
                v = float(v)
                if np.isnan(v):
                    cells.append("-")
                elif pct_cols == "all" or c in pct_cols:
                    cells.append(f"{v * 100:.2f}%")
                elif v.is_integer() and abs(v) >= 1:
                    cells.append(str(int(v)))
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def deflated_sharpe(sr_ann, n_obs, n_trials, sr_trials_ann, skew=0.0, kurt=3.0, ppy=12):
    """Bailey·López de Prado(2014) 수축 샤프: 여러 조합 중 최고를 골랐을 때 진짜 샤프 > 0 일 확률"""
    from scipy.stats import norm
    sr = sr_ann / np.sqrt(ppy)
    var_tr = np.var(np.asarray(sr_trials_ann) / np.sqrt(ppy), ddof=1)
    g = 0.5772156649
    e_max = np.sqrt(var_tr) * ((1 - g) * norm.ppf(1 - 1.0 / n_trials) + g * norm.ppf(1 - 1.0 / (n_trials * np.e)))
    z = (sr - e_max) * np.sqrt(n_obs - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(norm.cdf(z)), float(e_max * np.sqrt(ppy))


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt
