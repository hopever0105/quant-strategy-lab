# -*- coding: utf-8 -*-
"""BRAIN ⑦ 공용 모듈 — 시차 둔 교차검증·트리플 배리어 레이블·가격 특징 (1-4~1-6 머신러닝 항목이 가져다 씀)

쓰는 법 (다른 폴더에서)
    import sys; sys.path.insert(0, r"...\\strategies\\ml_cv_label")
    import ml_cv as M
    mk = M.market("KR")                                   # bollinger_meanrev 캐시(한국 ohlc_panel.load(), 상장폐지 포함)
    ev = M.event_dates(mk, freq="W")                      # 표본 날짜(매주 마지막 거래일) 또는 "M"(월말)
    X  = M.price_features(mk, ev)                         # 그날까지 값만, 날짜별 백분위 순위
    lb = M.triple_barrier(mk, ev, h=21, pt=1.0, sl=1.0)   # 레이블 + 레이블 끝 날짜 t1
    for tr, te in M.PurgedKFold(5, embargo=0.01).split(lb["d"], lb["t1"]): ...
    for tr, te, tag in M.walk_forward(lb["d"], lb["t1"], years=range(2010, 2027)): ...

정의
- 표본 = (날짜 d, 종목). d 는 신호일(그날 종가까지 앎). 진입은 다음 거래일 종가(d+1), 레이블은 d+1 종가부터 최대 h 거래일 경로.
- t1 = 레이블이 정해진 날(배리어에 닿은 날 또는 d+1+h). purge 는 이 t1 으로 한다.
- 트리플 배리어: 폭 = 그날 20일 일간 수익 표준편차 × √h × (pt 또는 sl). 위 선 먼저 → +1, 아래 선 먼저 → −1,
  둘 다 안 닿으면 h 일째 수익 부호(vertical='sign') 또는 0(vertical='zero'). excess=True 면 경로를 '종목 − 유니버스 동일가중'으로.
- 고정 기간 레이블: d+1 → d+1+h 수익이 그날 유니버스 중앙값보다 크면 1.
- PurgedKFold: 날짜 단위로 연속 구간 k 개를 검증으로. 학습에서 ① 레이블 구간 [d, t1] 이 검증 구간 [검증 첫 날, 검증 표본 t1 최대] 과
  겹치는 표본 제거(purge) ② 검증 구간 뒤 embargo(전체 날짜 수 × 비율)만큼 날짜의 표본 제거.
- walk_forward: 해마다(또는 주어진 경계마다) 그 해를 검증, 학습은 그 전 전부(확장) 또는 최근 n 년(이동), t1 < 검증 첫 날 − embargo 일만 학습.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "bollinger_meanrev"))
import bb_lib as B   # noqa: E402

E = B.E
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 데이터
def market(name):
    """bollinger_meanrev/work/mk_*.pkl (= dual_momentum data.py·setup.py, 한국은 quant/ohlc_panel.load()). KRX 요청 없음"""
    return B.market(name)


def event_dates(mk, freq="W"):
    """표본 날짜: 유니버스가 있는 날 중 매주(W)·매월(M) 마지막 거래일. 마지막 h 일은 레이블이 없어서 나중에 빠짐"""
    idx = mk["U"].index
    s = pd.Series(idx, index=idx)
    per = idx.to_period("W-FRI") if freq == "W" else idx.to_period("M")
    return pd.DatetimeIndex(s.groupby(per).max().values)


# ---------------------------------------------------------------- 특징
FEATS = ["r5", "r21", "mom12_1", "mom6_1", "vol20", "vol60", "z20", "ma200", "max21", "min21"]


def price_features(mk, dates, rank=True):
    """그날 종가까지의 값만 쓰는 가격 특징(가격 수준은 쓰지 않음 — 수정주가 수준은 미래 분할 정보가 섞임).
    반환 long DataFrame: d, code, 특징들(rank=True 면 날짜별 유니버스 안 백분위 0~1)"""
    CF = mk["C"].ffill().astype("float64")
    R = mk["R"].astype("float64")
    U = mk["U"]
    lg = np.log(CF)
    f = {
        "r5": lg - lg.shift(5),
        "r21": lg - lg.shift(21),
        "mom12_1": lg.shift(21) - lg.shift(252),
        "mom6_1": lg.shift(21) - lg.shift(126),
        "vol20": R.rolling(20, min_periods=15).std(),
        "vol60": R.rolling(60, min_periods=40).std(),
        "z20": (CF - CF.rolling(20, min_periods=20).mean()) / CF.rolling(20, min_periods=20).std(),
        "ma200": lg - np.log(CF.rolling(200, min_periods=200).mean()),
        "max21": R.rolling(21, min_periods=15).max(),
        "min21": R.rolling(21, min_periods=15).min(),
    }
    dates = pd.DatetimeIndex([d for d in dates if d in U.index])
    um = U.loc[dates]
    out = []
    for k, v in f.items():
        x = v.reindex(dates).where(um)
        if rank:
            x = x.rank(axis=1, pct=True)
        out.append(x.stack().rename(k))
    X = pd.concat(out, axis=1)
    X.index.names = ["d", "code"]
    return X.reset_index()


# ---------------------------------------------------------------- 레이블
def _paths(mk, dates, h, entry_lag=1):
    """날짜마다 (종목 × 1..h) 누적 수익 경로(진입 = d+entry_lag 종가). 상장폐지 뒤는 마지막 가격 그대로(수익 0)"""
    CF = mk["C"].ffill().astype("float64")
    cidx = CF.index
    pos = {d: i for i, d in enumerate(cidx)}
    for d in dates:
        i = pos[d] + entry_lag
        if i + h >= len(cidx):
            continue
        base = CF.values[i]
        P = CF.values[i + 1: i + 1 + h] / base - 1.0          # h × 종목
        yield d, i, P, cidx


def triple_barrier(mk, dates, h=21, pt=1.0, sl=1.0, vertical="sign", excess=False, vol_win=20, entry_lag=1):
    """반환 long DataFrame: d, code, y(+1/−1/0), ret(레이블이 정해진 날까지 수익), hit(+1 위, −1 아래, 0 시간), t1, days"""
    R = mk["R"].astype("float64")
    vol = R.rolling(vol_win, min_periods=int(vol_win * 0.75)).std()
    U = mk["U"]
    cols = U.columns
    rows = []
    for d, i, P, cidx in _paths(mk, [x for x in dates if x in U.index], h, entry_lag):
        u = U.loc[d].values & ~np.isnan(P[0]) & ~np.isnan(mk["C"].ffill().values[i])
        if excess:
            ew = np.nanmean(np.where(u[None, :], P, np.nan), axis=1)      # 같은 날 유니버스 동일가중 경로
            P = P - ew[:, None]
        w = vol.loc[d].values * np.sqrt(h)
        ok = u & np.isfinite(w) & (w > 0)
        if not ok.any():
            continue
        Pk, wk = P[:, ok], w[ok]
        up = Pk >= pt * wk[None, :]
        dn = Pk <= -sl * wk[None, :]
        big = h + 10
        fu = np.where(up.any(0), up.argmax(0), big)
        fd = np.where(dn.any(0), dn.argmax(0), big)
        first = np.minimum(fu, fd)
        hit = np.where(first == big, 0, np.where(fu < fd, 1, np.where(fd < fu, -1, 0)))
        # 같은 날 위·아래 둘 다(갭) → 그날 수익 부호로
        both = (fu == fd) & (fu < big)
        k_end = np.where(first == big, h - 1, first)
        ret = Pk[k_end, np.arange(Pk.shape[1])]
        hit = np.where(both, np.sign(ret), hit).astype(int)
        if vertical == "sign":
            y = np.where(hit != 0, hit, np.sign(ret)).astype(int)
        else:
            y = hit
        t1 = cidx[i + 1 + k_end]
        rows.append(pd.DataFrame({"d": d, "code": cols[ok], "y": y, "ret": ret, "hit": hit, "t1": t1, "days": k_end + 1}))
    return pd.concat(rows, ignore_index=True)


def fixed_label(mk, dates, h=21, entry_lag=1):
    """고정 기간: d+1 → d+1+h 수익, 그날 유니버스 중앙값보다 크면 1(아니면 −1). 반환 d, code, y, ret, t1"""
    U = mk["U"]
    cols = U.columns
    rows = []
    for d, i, P, cidx in _paths(mk, [x for x in dates if x in U.index], h, entry_lag):
        r = P[-1]
        ok = U.loc[d].values & np.isfinite(r) & np.isfinite(mk["C"].ffill().values[i])
        if ok.sum() < 20:
            continue
        rr = r[ok]
        y = np.where(rr > np.median(rr), 1, -1)
        rows.append(pd.DataFrame({"d": d, "code": cols[ok], "y": y, "ret": rr, "t1": cidx[i + h]}))
    return pd.concat(rows, ignore_index=True)


def avg_uniqueness(df, cidx):
    """종목마다 레이블 구간 [d+1, t1] 이 몇 개 겹치는지 세서 평균 고유도(1/겹침 수의 평균). 표본 가중치로 씀"""
    pos = pd.Series(np.arange(len(cidx)), index=cidx)
    s = pos.reindex(df["d"]).values + 1
    e = pos.reindex(df["t1"]).values
    out = np.ones(len(df))
    for code, g in df.groupby("code").indices.items():
        a, b = s[g], e[g]
        lo, hi = a.min(), b.max()
        cnt = np.zeros(hi - lo + 2)
        np.add.at(cnt, a - lo, 1)
        np.add.at(cnt, b - lo + 1, -1)
        c = np.cumsum(cnt)[:-1]
        inv = np.concatenate([[0.0], np.cumsum(1.0 / np.maximum(c, 1))])
        out[g] = (inv[b - lo + 1] - inv[a - lo]) / (b - a + 1)
    return out


# ---------------------------------------------------------------- 교차검증
class PurgedKFold:
    """날짜 단위 연속 k 구간. purge(레이블 겹침 제거) + embargo(검증 뒤 날짜 비율만큼 제거).
    purge=False, embargo=0 이면 '섞지 않은 보통 K-fold'와 같음"""

    def __init__(self, n_splits=5, embargo=0.01, purge=True):
        self.n, self.emb, self.purge = n_splits, embargo, purge

    def split(self, d, t1):
        d = pd.DatetimeIndex(d)
        t1 = pd.DatetimeIndex(t1)
        ud = np.array(sorted(set(d)))
        n_emb = int(len(ud) * self.emb)
        chunks = np.array_split(np.arange(len(ud)), self.n)
        dv, tv = d.values, t1.values
        for ch in chunks:
            t0 = ud[ch[0]]
            tlast = ud[ch[-1]]
            te = np.where((dv >= t0) & (dv <= tlast))[0]
            tmax = tv[te].max()
            emb_end = ud[min(ch[-1] + n_emb, len(ud) - 1)] if n_emb > 0 else tlast
            if self.purge:
                after = max(tmax, emb_end)
                tr = np.where(((tv < t0) & (dv < t0)) | (dv > after))[0]
            else:
                tr = np.where((dv < t0) | (dv > emb_end))[0]
            yield tr, te


def shuffled_kfold(n, n_splits=5, seed=0):
    """비교용: 표본을 섞은 보통 K-fold(시간 무시) — 레이블 겹침으로 부풀려짐"""
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    for te in np.array_split(p, n_splits):
        m = np.ones(n, bool)
        m[te] = False
        yield np.where(m)[0], np.sort(te)


def walk_forward(d, t1, years, embargo_days=5, window=None, cidx=None):
    """해마다 검증. 학습 = 검증 시작 전 표본 중 t1 < 검증 시작 − embargo_days(거래일). window(년)이면 이동 창.
    반환 (train_idx, test_idx, year)"""
    d = pd.DatetimeIndex(d)
    t1 = pd.DatetimeIndex(t1)
    dv, tv = d.values, t1.values
    for y in years:
        t0 = pd.Timestamp(f"{y}-01-01")
        te = np.where((d.year == y))[0]
        if len(te) == 0:
            continue
        if cidx is not None and embargo_days > 0:
            k = cidx.searchsorted(t0)
            cut = cidx[max(k - embargo_days, 0)]
        else:
            cut = t0 - pd.Timedelta(days=int(embargo_days * 1.4))
        m = (tv < np.datetime64(cut)) & (dv < np.datetime64(t0))
        if window is not None:
            m &= dv >= np.datetime64(pd.Timestamp(f"{y - window}-01-01"))
        tr = np.where(m)[0]
        if len(tr) == 0:
            continue
        yield tr, te, y


def check_no_overlap(d, t1, tr, te):
    """학습 표본의 [d, t1] 이 검증 구간 [min d, max t1] 과 겹치는 개수(0 이어야 함)"""
    d = pd.DatetimeIndex(d).values
    t1 = pd.DatetimeIndex(t1).values
    a, b = d[te].min(), t1[te].max()
    return int(((d[tr] <= b) & (t1[tr] >= a)).sum())


# ---------------------------------------------------------------- 평가
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y > 0, p)


def daily_ic(df, score="p", target="ret"):
    """날짜별 순위 상관(스피어만) 평균·t"""
    ic = df.groupby("d").apply(lambda g: g[score].rank().corr(g[target].rank()) if len(g) > 20 else np.nan).dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), ic
