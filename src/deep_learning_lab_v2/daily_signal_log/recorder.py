# -*- coding: utf-8 -*-
"""매일 신호 기록기(모의, 실매매 없음). 1-20 지정 규칙(변동성 상위 1/3 + 확률 비례 금액)의 신호를
그 날 아침에 아는 정보만으로 다시 계산하고, 장 마감 뒤 장중 수익을 붙여 results/signal_log.csv 에 쌓는다.
KRX 요청 없음(DB·야후 일봉만). build() 는 1-20 step1_data.py 와 같은 특성·같은 로지스틱을 독립으로 다시 구현한 것."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from _db import q
HERE = Path(__file__).resolve().parent
TRAIN = {"005930": "삼성전자", "000660": "SK하이닉스", "091160": "KODEX 반도체"}
ETF = ["091160", "091230"]; MKT = "069500"
NAMES = {**TRAIN, "091230": "TIGER 반도체"}
US = ["SPY", "QQQ", "SOXX"]; SEQ = 20; TEST_START = 2014
COSTS = (0.0010, 0.0015)
THR = 0.8   # 확률 백분위 기준선(3-3 규칙)

def us_returns(use_yahoo=True, upto=None):
    """미국 일간 수익률. DB(us_price) 끝 이후는 야후 수정종가 수익률로 이음(가격 수준이 아니라 수익률로 이어 붙여 보정 차이를 피함)."""
    d = q(f"SELECT 날짜, 티커, 종가, 수정종가 FROM us_price WHERE 티커 IN ({', '.join(repr(t) for t in US)}) AND 날짜 >= '2002-01-01'")
    d["날짜"] = pd.to_datetime(d["날짜"]); d["가격"] = d["수정종가"].fillna(d["종가"])
    px = d.pivot(index="날짜", columns="티커", values="가격").sort_index()[US].dropna()
    ret = px.pct_change(fill_method=None); src = pd.Series("DB", index=px.index)
    db_end = px.index.max()
    if use_yahoo:
        import yfinance as yf
        y = yf.download(US, start=(db_end - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), progress=False, auto_adjust=True)["Close"][US].dropna()
        y.index = pd.to_datetime(y.index).tz_localize(None); yr = y.pct_change(fill_method=None)
        new = yr[yr.index > db_end].dropna()
        ret = pd.concat([ret, new]); src = pd.concat([src, pd.Series("야후", index=new.index)])
        overlap = yr[(yr.index <= db_end) & (yr.index >= db_end - pd.Timedelta(days=5))].dropna()
        ov = (overlap - ret.reindex(overlap.index)).abs().max().max() if len(overlap) else np.nan
    else:
        ov = np.nan
    ret = ret.dropna()
    if upto is not None: ret = ret[ret.index <= upto]; src = src[src.index <= upto]
    return ret, src.reindex(ret.index), db_end, ov

def us_features(ret):
    f = pd.DataFrame(index=ret.index)
    for t in US: f[f"us_{t}"] = ret[t]
    f["us_SOXX_minus_SPY"] = ret["SOXX"] - ret["SPY"]
    f["us_SOXX_5d"] = (1 + ret["SOXX"]).rolling(5).apply(np.prod, raw=True) - 1
    return f.dropna()

def load_kr(upto=None):
    kr = q("SELECT 날짜, 종목코드, 시가, 고가, 저가, 종가, 거래량 FROM kor_price WHERE 종목코드 IN ('005930','000660') AND 날짜 >= '2002-01-01'")
    etf = q(f"SELECT BAS_DD AS 날짜, ISU_CD AS 종목코드, TDD_OPNPRC AS 시가, TDD_HGPRC AS 고가, TDD_LWPRC AS 저가, TDD_CLSPRC AS 종가, ACC_TRDVOL AS 거래량 FROM krx_etf_daily WHERE ISU_CD IN ({', '.join(repr(k) for k in ETF + [MKT])})").drop_duplicates(subset=["날짜", "종목코드"], keep="first")
    raw = pd.concat([kr, etf], ignore_index=True); raw["날짜"] = pd.to_datetime(raw["날짜"])
    for c in ["시가", "고가", "저가", "종가", "거래량"]: raw[c] = pd.to_numeric(raw[c], errors="coerce")
    if upto is not None: raw = raw[raw["날짜"] <= upto]
    return raw

def align_us(dates, frame):
    left = pd.DataFrame({"날짜": pd.DatetimeIndex(dates)}); r = frame.copy(); r.index.name = "날짜"
    return pd.merge_asof(left, r.reset_index(), on="날짜", direction="backward", allow_exact_matches=False).set_index("날짜")

def build(use_yahoo=True, upto=None):
    """반환: (ETF별 신호 표, 정보 dict). upto 를 주면 그 날짜까지의 자료만 쓴 것처럼 계산(미래정보 점검용)."""
    ret, src, db_end, ov = us_returns(use_yahoo, upto)
    usf = us_features(ret); US_COLS = list(usf.columns)
    raw = load_kr(upto)
    FEATS = US_COLS + ["gap", "prev_intra", "prev_ret", "prev_ret5", "prev_volz", "is_hynix", "is_etf"]
    frames = {}
    for code in list(NAMES) + [MKT]:
        k = raw[raw["종목코드"] == code].sort_values("날짜").set_index("날짜")
        k = k[(k["시가"] > 0) & (k["거래량"] > 0)].copy()
        k["gap"] = k["시가"] / k["종가"].shift(1) - 1; k["intra"] = k["종가"] / k["시가"] - 1
        k["ret"] = k["종가"].pct_change(fill_method=None)
        k["prev_intra"] = k["intra"].shift(1); k["prev_ret"] = k["ret"].shift(1)
        k["prev_ret5"] = k["종가"].pct_change(5, fill_method=None).shift(1)
        lv = np.log(k["거래량"]); k["prev_volz"] = ((lv - lv.rolling(20).mean()) / lv.rolling(20).std()).shift(1)
        k["is_hynix"] = 1.0 if code == "000660" else 0.0; k["is_etf"] = 1.0 if code in ETF else 0.0
        k["vol20"] = k["intra"].rolling(20).std().shift(1) * np.sqrt(252)
        ua = align_us(k.index, usf)
        for c in US_COLS: k[c] = ua[c].values
        k["us_asof"] = align_us(k.index, pd.DataFrame({"d": usf.index.to_series().values}, index=usf.index))["d"].values
        k = k[(k["ret"].abs() < 0.35) | k["ret"].isna()]; k = k[k["gap"].abs() < 0.3]
        frames[code] = k
    X, Y, D, CODE = [], [], [], []
    for code in NAMES:
        k = frames[code]; f = k[FEATS].values
        for i in range(SEQ - 1, len(k)):
            win = f[i - SEQ + 1: i + 1]
            if np.isnan(win).any() or np.isnan(k["intra"].iloc[i]): continue
            X.append(win); Y.append(int(k["intra"].iloc[i] > 0)); D.append(k.index[i]); CODE.append(code)
    X = np.array(X); Y = np.array(Y); D = pd.DatetimeIndex(D); CODE = np.array(CODE); nf = X.shape[2]
    is_train = np.isin(CODE, list(TRAIN))
    # 오늘(장중 수익이 아직 없는 날)의 마지막 특성: 특성 창 20일에 결측이 없으면 신호를 낼 수 있음
    pend = []
    for code in ETF:
        k = frames[code]; f = k[FEATS].values
        for i in range(SEQ - 1, len(k)):
            if np.isnan(f[i - SEQ + 1: i + 1]).any(): continue
            if k.index[i] > D[CODE == code].max() if (CODE == code).any() else False:
                pend.append((code, i))
    rows = []
    last_year = max(k.index.max().year for k in frames.values())
    models = {}
    for yr in range(TEST_START, last_year + 1):
        tr = np.where((D < pd.Timestamp(f"{yr}-01-01")) & is_train)[0]
        if len(tr) < 1000: continue
        sc = StandardScaler().fit(X[tr].reshape(-1, nf))
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X[tr].reshape(-1, nf)), Y[tr]) if False else None
        xtr = sc.transform(X[tr].reshape(-1, nf)).reshape(-1, SEQ, nf)
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(xtr[:, -1, :], Y[tr])
        ptr = np.sort(lr.predict_proba(xtr[:, -1, :])[:, 1]); models[yr] = (sc, lr, ptr)
    out = []
    for code in ETF:
        k = frames[code]; f = k[FEATS].values
        vthr = k["vol20"].expanding(250).quantile(2 / 3).shift(1)
        for i in range(SEQ - 1, len(k)):
            dt = k.index[i]; win = f[i - SEQ + 1: i + 1]
            if dt.year < TEST_START or dt.year not in models or np.isnan(win).any(): continue
            sc, lr, ptr = models[dt.year]
            last = sc.transform(win[-1:]); pr = lr.predict_proba(last)[0, 1]
            pct = np.searchsorted(ptr, pr, side="right") / len(ptr)
            v = k["vol20"].iloc[i]; th = vthr.iloc[i]
            hi = bool(v > th) if not (np.isnan(v) or np.isnan(th)) else False
            sig = bool(pct > THR and hi)
            w = float(np.clip(0.5 + 0.5 * (pct - THR) / (1 - THR), 0.5, 1.0)) if sig else 0.0
            intra = k["intra"].iloc[i]
            out.append({"date": dt, "code": code, "name": NAMES[code], "us_asof": pd.Timestamp(k["us_asof"].iloc[i]) if not pd.isna(k["us_asof"].iloc[i]) else pd.NaT,
                        "prob": pr, "pct": pct, "vol20": v, "vol_thr": th, "vol_hi": hi, "signal": sig, "weight": w,
                        "open": k["시가"].iloc[i], "close": k["종가"].iloc[i], "intra": intra})
    df = pd.DataFrame(out)
    df["us_source"] = src.reindex(df["us_asof"]).values
    for c in COSTS:
        df[f"net_{int(c*10000)}bp"] = np.where(df["signal"], df["intra"] * df["weight"] - c * df["weight"], 0.0)
    mk = frames[MKT]["intra"]; df["mkt_intra"] = mk.reindex(df["date"]).values
    return df.sort_values(["code", "date"]).reset_index(drop=True), {"us_db_end": db_end, "yahoo_overlap_maxdiff": ov, "us_last": ret.index.max()}
