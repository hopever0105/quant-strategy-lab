# -*- coding: utf-8 -*-
"""
자산 히트맵 CNN 보완 공용 함수
- 원본: 06_퀀트공부/딥러닝/02_합성곱_CNN.py [추가 전략 2] 셀 (그림·정답·CNN·200일선 매매). 원본은 수정하지 않고 여기로 옮겨 나눔.
- 나눔: 데이터(load_px, load_vix) / 그림·정답(build) / 모델(build_cnn, fit_cnn, fit_logit) / 예측 저장(worker) / 매매(bt) / 성과(perf)
실매매 없음(포트폴리오용 검증).
"""
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
CH = os.path.join(BASE, "charts")
WORK = os.path.join(BASE, "work")
for _d in (RES, CH, WORK):
    os.makedirs(_d, exist_ok=True)

# 2-22 공용 함수(DB 접속·거시·md_table·deflated_sharpe) 재사용
sys.path.insert(0, os.path.join(os.path.dirname(BASE), "mlp_allocation"))
import ma_lib as M  # noqa: E402

OLD22 = os.path.join(os.environ.get("DL_RESULTS_HOME", "dl_results"), "추가2-2_CNN_급락위험_200일선결합")
ASSETS = M.ASSETS
LOOKBACK = 20
SEED = 42


def load_px():
    """sample_etf 일별 수정종가 (2-22 캐시 재사용)"""
    return M.load_px()


def build(px, target="SPY", horizon=5, drop=-0.03, lookback=LOOKBACK):
    """원본 2-2 셀과 같은 그림·정답.
    z = 일간수익 / 최근 252일 표준편차(최소 126일), ±4로 자름, 모든 자산 값 있는 날부터
    X[t] = z[t-19..t] (20 x 10), y[t] = 다음 horizon 거래일 중 target 종가가 오늘보다 drop 이하인 날이 있으면 1"""
    ret = px.pct_change(fill_method=None)
    z = (ret / ret.rolling(252, min_periods=126).std()).clip(-4, 4).dropna()
    p = px[target]
    fwd_min = pd.concat([p.shift(-h) for h in range(1, horizon + 1)], axis=1).min(axis=1) / p - 1
    fwd_min[p.shift(-horizon).isna()] = np.nan
    vals = z.values
    X = np.stack([vals[i - lookback + 1: i + 1] for i in range(lookback - 1, len(vals))])[..., None].astype("float32")
    dates = z.index[lookback - 1:]
    fm = fwd_min.reindex(dates)
    y = (fm <= drop).astype(int).values
    has_y = fm.notna().values
    return dict(X=X, y=y, has_y=has_y, dates=dates, fm=fm, ret=ret, z=z)


def build_cnn(n_assets, seed, lookback=LOOKBACK):
    """원본과 같은 구조: Conv16(3x3) - Pool(2,1) - Conv32(3x3) - Pool(2,2) - Dense32 - Dropout0.3 - sigmoid"""
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    inp = Input(shape=(lookback, n_assets, 1))
    x = Conv2D(16, (3, 3), padding="same", activation="relu")(inp)
    x = MaxPooling2D((2, 1))(x)
    x = Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = MaxPooling2D((2, 2 if n_assets >= 4 else 1))(x)
    x = Flatten()(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation="sigmoid")(x)
    m = Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return m


def fit_cnn(x_tr, y_tr, seed, epochs=15):
    from tensorflow.keras.callbacks import EarlyStopping
    w1 = (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)
    m = build_cnn(x_tr.shape[2], seed, x_tr.shape[1])
    m.fit(x_tr, y_tr, epochs=epochs, batch_size=64, validation_split=0.15, verbose=0,
          class_weight={0: 1.0, 1: float(w1)}, callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])
    return lambda arr: m.predict(arr, verbose=0, batch_size=1024).ravel()


def train_positions(dates, has_y, yr, horizon):
    """원본과 같음: 예측 해 첫날보다 horizon 일 앞까지(정답이 예측 해로 넘어가지 않게)"""
    te_pos = np.where(dates.year == yr)[0]
    if len(te_pos) == 0:
        return None, None
    tr_pos = np.arange(0, max(te_pos[0] - horizon, 0))
    tr_pos = tr_pos[has_y[tr_pos]]
    return tr_pos, te_pos


# ---------------------------------------------------------------- 매매·성과
def bt(hold, spy_ret, days, cost=0.0005, delay=0, cash=None):
    """hold: days 와 같은 길이 0~1 비중 (그날 종가까지 정보로 정한 값)
    delay=0: 원본처럼 그날 종가에 바꿔 다음 날 수익 (신호 종가 = 체결 종가)
    delay=1: 다음 날 종가에 바꿔 그다음 날 수익 (미래정보 규칙: 신호 다음 날 진입)
    cash: 날짜별 현금 일수익(없으면 0)"""
    pos = pd.Series(np.asarray(hold, dtype=float), index=days)
    pos = pos.shift(delay).fillna(0.0) if delay else pos
    r_spy = spy_ret.reindex(days).fillna(0.0)
    c = cash.reindex(days).fillna(0.0) if cash is not None else 0.0
    held = pos.shift(1)
    r = held * r_spy + (1 - held) * c
    trade = pos.diff().abs()
    trade.iloc[0] = abs(pos.iloc[0])
    net = (r - trade.shift(1) * cost).iloc[1:]
    return net, float(pos.mean()), int((trade > 1e-9).sum())


def perf(r, ppy=252):
    return M.perf(r, ppy)


def diff_t(r, b, lags=5):
    import statsmodels.api as sm
    d = (pd.Series(r) - pd.Series(b).reindex(pd.Series(r).index)).dropna()
    m = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0] * 252), float(m.tvalues[0])


md_table = M.md_table
yearly = M.yearly
setup_plot = M.setup_plot


def cash_daily(days):
    dg = M.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()
    return (dg.reindex(days, method="ffill") / 100 / 252)


def load_vix(days):
    v = M.load_macro_daily(["VIXCLS"])["VIXCLS"].ffill()
    return v.reindex(days, method="ffill")
