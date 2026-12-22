# -*- coding: utf-8 -*-
"""
오토인코더 페어 트레이딩 공용 코드
원본: 06_퀀트공부/딥러닝/04_오토인코더.py [추가 전략 4-2] 셀 (원본 파일은 고치지 않고 함수만 옮김)

데이터 두 가지
- mode="db"   : 원본과 똑같이 MySQL kor_price 종가(현재 상장 위주) + 하루 |수익| >= 35% 는 결측 처리. 재현 확인용.
- mode="panel": quant/ohlc_panel.load() 경유 dual_momentum/data.py load_kr() (상장폐지 포함, 액면분할·감자 보정된 수정주가).
               유니버스 거래대금도 같은 패널(amt). 실제 판정은 이 자료로 한다.

짝 고르기: 형성 기간(F일) 표준화 일간수익률 (종목 x F) -> 오토인코더 6차원 / PCA 6차원 / 1-상관 거리
규칙: 기본 / 업종 / 공적분(Engle-Granger p<0.05, 가까운 순으로 coint_try 개까지 검정) / 업종+공적분
매매: 형성 기간 로그가격 회귀(a = alpha + beta b) 잔차의 z, |z|>entry 진입, 0 지나면 청산, |z|>=stop 손절(그 기간 재진입 금지), 기간 끝 청산
     delay=0 : 원본(그날 종가 신호 -> 그날 종가 체결, 다음 날 수익부터)
     delay=1 : 신호 다음 거래일 종가 체결
자금: 짝마다 매수 0.5 + 공매도 0.5, 10칸 같은 비중(못 채운 칸은 현금 0 또는 이자), 한 종목 한쪽 비용 cost_leg
"""
import os
import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
QUANT = HERE.parents[3] / "quant"
STRAT = HERE.parent
WORK = HERE / "work"
RES = HERE / "results"
CH = HERE / "charts"
for p in (WORK, RES, CH):
    p.mkdir(exist_ok=True)
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(STRAT / "dual_momentum"))

SEED = 42
LATENT = 6
NPAIR = 10
TRADE = 126
COST_LEG = 0.002
COINT_P = 0.05
METHODS = ["오토인코더", "PCA", "상관계수"]
RULES = ["기본", "업종", "공적분", "업종+공적분"]

_engine = None


def engine():
    global _engine
    if _engine is None:
        from dotenv import load_dotenv
        from sqlalchemy import create_engine
        load_dotenv(dotenv_path=QUANT / ".env")
        u, p, h = os.getenv("DB_USER"), os.getenv("DB_PASSWORD"), os.getenv("DB_HOST", "127.0.0.1")
        po, n = os.getenv("DB_PORT", "3306"), os.getenv("DB_NAME", "stock_db")
        _engine = create_engine(f"mysql+pymysql://{u}:{p}@{h}:{po}/{n}?charset=utf8mb4", pool_pre_ping=True)
    return _engine


def sql(q):
    return pd.read_sql(q, engine())


# ------------------------------------------------------------------ 데이터
def load_data(mode="panel", start="2012-01-01", universe=100):
    """반환 dict: days, ret(DataFrame, 결측=거래 없음), logp, top{연도: [코드]}, names, sec_wics, sec_krx, start"""
    fn = WORK / f"data_{mode}_{start[:4]}_{universe}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    y0 = pd.Timestamp(start).year
    if mode == "db":
        liq = sql("SELECT 종목코드, YEAR(날짜) AS 연도, AVG(종가 * 거래량) AS 평균거래대금, COUNT(*) AS 일수 "
                  f"FROM kor_price WHERE 날짜 >= '{y0 - 1}-01-01' GROUP BY 종목코드, YEAR(날짜)")
        liq = liq[liq["일수"] >= 200]
        top = {int(y): g.nlargest(universe, "평균거래대금")["종목코드"].tolist() for y, g in liq.groupby("연도")}
        codes = sorted(set(c for v in top.values() for c in v))
        raw = sql("SELECT 날짜, 종목코드, 종가 FROM kor_price "
                  f"WHERE 날짜 >= '{pd.Timestamp(start) - pd.DateOffset(years=1):%Y-%m-%d}' "
                  f"AND 종목코드 IN ({', '.join(repr(c) for c in codes)})")
        raw["날짜"] = pd.to_datetime(raw["날짜"])
        px = raw.pivot(index="날짜", columns="종목코드", values="종가").sort_index()
        ret = px.pct_change(fill_method=None)
        ret = ret.where(ret.abs() < 0.35)
        adj = (1 + ret.fillna(0.0)).cumprod().where(px.ffill().notna())
        logp = np.log(adj)
        nm = sql("SELECT 종목코드, 종목명 FROM kor_ticker WHERE 기준일 = (SELECT MAX(기준일) FROM kor_ticker)")
        names = dict(zip(nm["종목코드"], nm["종목명"]))
        n_breaks = None
    else:
        import data as D
        d = D.load_kr()
        c = d["c"]
        amt = d["amt"]
        has = c.notna()
        yrs = c.index.year
        liq_mean = amt.where(has).groupby(yrs).mean()
        liq_days = has.groupby(yrs).sum()
        top = {}
        for y in liq_mean.index:
            if y < y0 - 1:
                continue
            m = liq_mean.loc[y][liq_days.loc[y] >= 200].dropna()
            top[int(y)] = m.nlargest(universe).index.tolist()
        codes = sorted(set(c_ for v in top.values() for c_ in v))
        lo = pd.Timestamp(start) - pd.DateOffset(years=1)
        cc = c.loc[lo:, codes]
        ret = cc.pct_change(fill_method=None)            # 거래 없는 날·상장 전후 = 결측
        # 거래정지 뒤 재개일: 앞값 채운 가격 대비 수익(정지 기간 변화가 재개일에 반영)
        rf = cc.ffill().pct_change(fill_method=None)
        ret = ret.where(ret.notna(), rf.where(cc.notna()))
        adj = cc.ffill()
        logp = np.log(adj).where(cc.ffill().notna())
        names = d["names"].to_dict() if hasattr(d["names"], "to_dict") else dict(d["names"])
        n_breaks = len(d["breaks"])
        px = cc
    sec = sql("SELECT CMP_CD, SEC_NM_KOR FROM kor_sector WHERE 기준일 = (SELECT MAX(기준일) FROM kor_sector)")
    sec_wics = dict(zip(sec["CMP_CD"], sec["SEC_NM_KOR"]))
    L = pd.read_csv(QUANT / "cache" / "larry" / "listing_info_v4.csv", dtype=str).drop_duplicates("code").set_index("code")
    sec_krx = L["sector"].dropna().to_dict()
    out = dict(mode=mode, days=ret.index, ret=ret, logp=logp, top=top, names=names, sec_wics=sec_wics,
               sec_krx=sec_krx, start=start, n_breaks=n_breaks, px_notna=px.notna(),
               delist=L["delist"].dropna().to_dict())
    pd.to_pickle(out, fn)
    return out


def starts(D, months=(1, 7)):
    days = D["days"]
    y0 = pd.Timestamp(D["start"]).year
    out = []
    for y in range(y0 + 1, days.max().year + 1):
        for m in months:
            t = pd.Timestamp(f"{y}-{m:02d}-01")
            if (days >= t).any():
                out.append(days[days >= t][0])
    return out


def build_x(D, s, F, maxF=252):
    """기간 시작 s, 형성 F일 -> (univ, x(종목 x F 표준화 수익률), form_idx, trade_idx). 조건 안 맞으면 None"""
    days = D["days"]
    sp = days.get_loc(s)
    trade_idx = days[sp: sp + TRADE]
    if sp < maxF or len(trade_idx) < 20:
        return None
    form_idx = days[sp - F: sp]
    univ = [c for c in D["top"].get(s.year - 1, []) if c in D["ret"].columns]
    fr = D["ret"].loc[form_idx, univ]
    univ = [c for c in univ if fr[c].notna().mean() > 0.98]
    fr = D["ret"].loc[form_idx, univ].fillna(0.0)
    univ = [c for c in univ if fr[c].std() > 0]
    fr = fr[univ]
    x = ((fr - fr.mean()) / fr.std()).T.values
    return univ, x, form_idx, trade_idx, fr


# ------------------------------------------------------------------ 잠재공간·거리
def ae_latent(x, seed, epochs=300, latent=LATENT, noise=0.0, full_seed=True):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense, GaussianNoise
    tf.keras.backend.clear_session()
    if full_seed:
        tf.keras.utils.set_random_seed(seed)
    else:
        tf.random.set_seed(seed)
    inp = Input(shape=(x.shape[1],))
    h0 = GaussianNoise(noise)(inp) if noise > 0 else inp
    h = Dense(32, activation="tanh")(h0)
    z = Dense(latent, activation="tanh")(h)
    h2 = Dense(32, activation="tanh")(z)
    out = Dense(x.shape[1], activation="linear")(h2)
    ae = Model(inp, out)
    ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    ae.fit(x, x, epochs=epochs, batch_size=16, verbose=0, shuffle=True)
    lat = Model(inp, z).predict(x, verbose=0)
    rec = float(np.mean((ae.predict(x, verbose=0) - x) ** 2))
    return lat, rec


def euclid(z):
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    sq = (z ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0))


def pca_dist(x, seed=SEED):
    from sklearn.decomposition import PCA
    return euclid(PCA(n_components=LATENT, random_state=seed).fit_transform(x))


def corr_dist(x):
    return 1 - np.corrcoef(x)


def lat_path(mode, F, seed, tag="ae"):
    return WORK / f"lat_{tag}_{mode}_F{F}_s{seed}.pkl"


def load_lat(mode, F, seed, tag="ae"):
    p = lat_path(mode, F, seed, tag)
    return pickle.load(open(p, "rb")) if p.exists() else None


# ------------------------------------------------------------------ 짝 고르기
class Coint:
    """공적분 p값 캐시 (같은 짝·같은 형성 기간이면 한 번만 계산)"""

    def __init__(self, D):
        self.D = D
        self.c = {}
        from statsmodels.tsa.stattools import coint
        self.f = coint

    def preload(self, D, path, F):
        """cm_build.py 가 만든 p 행렬을 캐시에 넣기"""
        mats = pickle.load(open(path, "rb"))
        days = D["days"]
        for s, (univ, M) in mats.items():
            sp = days.get_loc(s)
            f0 = days[sp - F]
            n = len(univ)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        self.c[(univ[i], univ[j], f0, F)] = float(M[i, j])
        return self

    def p(self, a, b, form_idx):
        k = (a, b, form_idx[0], len(form_idx))
        if k in self.c:
            return self.c[k]
        la, lb = self.D["logp"][a].loc[form_idx], self.D["logp"][b].loc[form_idx]
        ok = la.notna() & lb.notna()
        if ok.sum() < 60:
            v = 1.0
        else:
            try:
                v = float(self.f(la[ok].values, lb[ok].values)[1])
            except Exception:
                v = 1.0
        self.c[k] = v
        return v


def pick(dist, codes, n, rule, form_idx, CO, sector, coint_try=60, pmax=COINT_P):
    iu = np.triu_indices(len(codes), 1)
    order = np.argsort(dist[iu], kind="stable")
    used, pairs, tried = set(), [], 0
    for o in order:
        a, b = iu[0][o], iu[1][o]
        if a in used or b in used:
            continue
        ca, cb = codes[a], codes[b]
        if rule in ("업종", "업종+공적분"):
            sa, sb = sector.get(ca), sector.get(cb)
            if sa is None or sa != sb:
                continue
        p = np.nan
        if rule in ("공적분", "업종+공적분"):
            if tried >= coint_try:
                break
            tried += 1
            p = CO.p(ca, cb, form_idx)
            if not (p < pmax):
                continue
        pairs.append((ca, cb, float(dist[a, b]), p))
        used.update([a, b])
        if len(pairs) == n:
            break
    return pairs


# ------------------------------------------------------------------ 매매
def pair_arrays(D, a, b, form_idx, trade_idx):
    lp = D["logp"]
    la_f, lb_f = lp[a].loc[form_idx], lp[b].loc[form_idx]
    ok = la_f.notna() & lb_f.notna()
    beta, alpha = np.polyfit(lb_f[ok].values, la_f[ok].values, 1)
    resid = la_f - (alpha + beta * lb_f)
    mu, sd = resid.mean(), resid.std()
    z = ((lp[a].loc[trade_idx] - (alpha + beta * lp[b].loc[trade_idx])) - mu) / sd
    ra = D["ret"][a].loc[trade_idx].fillna(0.0).values
    rb = D["ret"][b].loc[trade_idx].fillna(0.0).values
    return z.ffill().fillna(0.0).values, ra, rb, float(beta)


def sim(zv, ra, rb, entry, stop, cost=COST_LEG, delay=0, fix_last=False):
    """반환: 일별 순수익 배열, 매매 목록 [사유, 보유일, 수익, 방향]"""
    stop = np.inf if stop is None else stop
    n = len(zv)
    pos = np.zeros(n)
    cur, blocked, e_i = 0, False, None
    trades = []
    for i in range(n - 1 - delay):
        if cur == 0 and not blocked:
            if entry < zv[i] < stop:
                cur, e_i = -1, i
            elif -stop < zv[i] < -entry:
                cur, e_i = 1, i
        elif cur != 0:
            reason = None
            if (cur == -1 and zv[i] <= 0) or (cur == 1 and zv[i] >= 0):
                reason = "수렴"
            elif abs(zv[i]) >= stop:
                reason, blocked = "손절", True
            if reason:
                trades.append([e_i, i, reason, cur])
                cur = 0
        pos[i] = cur
    if cur != 0:
        trades.append([e_i, n - 1 - delay, "기간끝", cur])
    # 신호 i -> 체결 i+delay 종가 -> 수익 i+delay+1 부터
    held = np.concatenate([np.zeros(1 + delay), pos[:n - 1 - delay]])
    gross = held * 0.5 * (ra - rb)
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos])))[:n - 1 - delay] * cost
    c = np.concatenate([np.zeros(1 + delay), dpos])
    net = gross - c
    if fix_last and held[-1] != 0:
        net[-1] -= abs(held[-1]) * cost          # 원본은 기간 마지막 날 청산 비용이 빠져 있음 -> 보완 1부터 넣음
    out = []
    for i0, i1, reason, d in trades:
        seg = net[i0 + 1 + delay: i1 + 2 + delay]
        out.append({"사유": reason, "보유일": i1 - i0, "수익": float(np.prod(1 + seg) - 1) if len(seg) else 0.0, "방향": d,
                    "_i0": i0, "_i1": i1})
    return net, out


# ------------------------------------------------------------------ 성과
def perf(r, ppy=252):
    r = pd.Series(r).dropna()
    if len(r) < 2 or r.std() == 0:
        return dict(CAGR=np.nan, 변동성=np.nan, 샤프=np.nan, MDD=np.nan, 누적=np.nan)
    cum = (1 + r).cumprod()
    yrs = len(r) / ppy
    return dict(CAGR=float(cum.iloc[-1] ** (1 / yrs) - 1), 변동성=float(r.std() * np.sqrt(ppy)),
                샤프=float(r.mean() / r.std() * np.sqrt(ppy)), MDD=float((cum / cum.cummax() - 1).min()),
                누적=float(cum.iloc[-1] - 1))


def nw_t(r, lags=5):
    import statsmodels.api as sm
    r = pd.Series(r).dropna()
    m = sm.OLS(r.values, np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0] * 252), float(m.tvalues[0])


def concat(lst):
    r = pd.concat(lst).sort_index()
    return r[~r.index.duplicated(keep="first")]


def yearly(d):
    out = {}
    for k, r in d.items():
        r = pd.Series(r).dropna()
        out[k] = (1 + r).groupby(r.index.year).prod() - 1
    return pd.DataFrame(out)


def trade_stats(tl):
    t = pd.DataFrame(tl)
    if len(t) == 0:
        return dict(매매수=0)
    return dict(매매수=len(t), 승률=float((t["수익"] > 0).mean()), 회평균=float(t["수익"].mean()),
                수렴비율=float((t["사유"] == "수렴").mean()), 손절비율=float((t["사유"] == "손절").mean()),
                기간끝비율=float((t["사유"] == "기간끝").mean()), 보유일=float(t["보유일"].mean()))


def md(df, pct=(), digits=3):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for c, v in zip(df.columns, row.values):
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("-")
                elif pct == "all" or c in pct:
                    cells.append(f"{v * 100:.2f}%")
                elif float(v).is_integer() and abs(v) >= 1:
                    cells.append(f"{int(v):,}")
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


# ------------------------------------------------------------------ 한 번 돌리기
def run(D, lat_by_F, forms=(252,), methods=METHODS, rules=RULES, grid=((2.0, 4.0),), cost=COST_LEG, delay=0,
        coint_try=60, sector=None, npair=NPAIR, maxF=252, CO=None, period_list=None, pmax=COINT_P,
        extra_dist=None, keep_pairs=True, fix_last=False):
    """lat_by_F: {F: {기간시작: 잠재좌표}} (오토인코더 쓸 때). extra_dist: {이름: f(univ, x, s, F) -> 거리행렬}
    반환: res{(F,meth,rule,entry,stop): Series}, trades{key: list}, pairs DataFrame"""
    sector = D["sec_wics"] if sector is None else sector
    CO = CO or Coint(D)
    res, trs, plog = {}, {}, []
    for s in (period_list or starts(D)):
        for F in forms:
            bx = build_x(D, s, F, maxF)
            if bx is None:
                continue
            univ, x, form_idx, trade_idx, fr = bx
            dists = {}
            for meth in methods:
                if meth == "오토인코더":
                    lat = lat_by_F[F].get(s)
                    if lat is None:
                        continue
                    dists[meth] = euclid(lat)
                elif meth == "PCA":
                    dists[meth] = pca_dist(x)
                elif meth == "상관계수":
                    dists[meth] = corr_dist(x)
                elif extra_dist and meth in extra_dist:
                    dists[meth] = extra_dist[meth](univ, x, s, F)
            arr = {}
            for meth, dist in dists.items():
                for rule in rules:
                    pairs = pick(dist, univ, npair, rule, form_idx, CO, sector, coint_try, pmax)
                    for a, b, _, _ in pairs:
                        if (a, b) not in arr:
                            arr[(a, b)] = pair_arrays(D, a, b, form_idx, trade_idx)
                    for entry, stop in grid:
                        key = (F, meth, rule, entry, stop)
                        tot = np.zeros(len(trade_idx))
                        for a, b, dd, p in pairs:
                            zv, ra, rb, beta = arr[(a, b)]
                            net, tl = sim(zv, ra, rb, entry, stop, cost, delay, fix_last)
                            tot = tot + net / npair
                            for t in tl:
                                t.update(a=a, b=b, 기간=s)
                            trs.setdefault(key, []).extend(tl)
                            if keep_pairs and (entry, stop) == grid[0]:
                                plog.append(dict(기간=s, 형성=F, 방법=meth, 규칙=rule, a=a, b=b, 거리=dd, 공적분p=p,
                                                 형성상관=float(np.corrcoef(fr[a], fr[b])[0, 1]),
                                                 매매기간수익=float(np.prod(1 + net) - 1), beta=beta))
                        res.setdefault(key, []).append(pd.Series(tot, index=trade_idx))
    res = {k: concat(v) for k, v in res.items()}
    return res, trs, pd.DataFrame(plog)


def label(k):
    F, meth, rule, entry, stop = k
    return f"{meth} · {rule} · 형성{F} · 진입{entry} · 손절{'없음' if stop is None else stop}"
