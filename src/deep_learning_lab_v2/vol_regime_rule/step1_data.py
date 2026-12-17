# -*- coding: utf-8 -*-
"""1단계 데이터: 추가3-3(deep_learning_lab 03_kr_us_lag_intraday.py [추가 전략 3-3])과 같은 특성·로지스틱 해마다 재학습으로
KODEX·TIGER 반도체의 '확률 백분위'를 만들어 panel.pkl 로 저장. LSTM은 쓰지 않음(1-21 에서 따로). KRX 요청 없음(DB만)."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from _db import q
from pathlib import Path
HERE = Path(__file__).resolve().parent

TRAIN = {"005930": "삼성전자", "000660": "SK하이닉스", "091160": "KODEX 반도체"}
EXTRA = {"091230": "TIGER 반도체"}
ETF = ["091160", "091230"]
NAMES = {**TRAIN, **EXTRA}
MKT = "069500"      # KODEX 200 (시장 장중 움직임, 수익 원천 분해용)
US = ["SPY", "QQQ", "SOXX"]; SEQ = 20; TEST_START = 2014

us = q(f"SELECT 날짜, 티커, 종가, 수정종가 FROM us_price WHERE 티커 IN ({', '.join(repr(t) for t in US)}) AND 날짜 >= '2002-01-01'")
us["날짜"] = pd.to_datetime(us["날짜"]); us["가격"] = us["수정종가"].fillna(us["종가"])
px = us.pivot(index="날짜", columns="티커", values="가격").sort_index()[US].dropna()
usf = pd.DataFrame(index=px.index)
for t in US: usf[f"us_{t}"] = px[t].pct_change(fill_method=None)
usf["us_SOXX_minus_SPY"] = usf["us_SOXX"] - usf["us_SPY"]
usf["us_SOXX_5d"] = px["SOXX"].pct_change(5, fill_method=None)
usf = usf.dropna(); US_COLS = list(usf.columns)
soxx_up200 = (px["SOXX"] > px["SOXX"].rolling(200).mean()).astype(float)
print(f"[미국] SOXX {px.index.min().date()}~{px.index.max().date()} {len(px)}일")

kr = q("SELECT 날짜, 종목코드, 시가, 고가, 저가, 종가, 거래량 FROM kor_price WHERE 종목코드 IN ('005930','000660') AND 날짜 >= '2002-01-01'")
etf = q(f"SELECT BAS_DD AS 날짜, ISU_CD AS 종목코드, TDD_OPNPRC AS 시가, TDD_HGPRC AS 고가, TDD_LWPRC AS 저가, TDD_CLSPRC AS 종가, ACC_TRDVOL AS 거래량 FROM krx_etf_daily WHERE ISU_CD IN ({', '.join(repr(k) for k in ETF + [MKT])})").drop_duplicates(subset=["날짜", "종목코드"], keep="first")
raw = pd.concat([kr, etf], ignore_index=True); raw["날짜"] = pd.to_datetime(raw["날짜"])
for c in ["시가", "고가", "저가", "종가", "거래량"]: raw[c] = pd.to_numeric(raw[c], errors="coerce")

def align_us(dates, frame):
    left = pd.DataFrame({"날짜": pd.DatetimeIndex(dates)}); r = frame.copy(); r.index.name = "날짜"
    return pd.merge_asof(left, r.reset_index(), on="날짜", direction="backward", allow_exact_matches=False).set_index("날짜")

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
    for w in (10, 20, 40):
        k[f"vol{w}"] = k["intra"].rolling(w).std().shift(1) * np.sqrt(252)     # 아침에 아는 최근 w일 장중 변동성
    ua = align_us(k.index, usf)
    for c in US_COLS: k[c] = ua[c].values
    k["soxx_up200"] = align_us(k.index, soxx_up200.to_frame("v"))["v"].values
    k["soxx_vol20"] = align_us(k.index, usf["us_SOXX"].rolling(20).std().to_frame("v"))["v"].values
    k = k[(k["ret"].abs() < 0.35) | k["ret"].isna()]; k = k[k["gap"].abs() < 0.3]
    frames[code] = k
print("[종목별 일수] " + ", ".join(f"{NAMES.get(c, '코스피200 ETF')} {len(v)}" for c, v in frames.items()))

# 데이터 검사(요약하지 않고 출력)
print("\n[데이터 검사]")
for code in ETF + [MKT]:
    k = frames[code]
    print(f"  {NAMES.get(code, 'KODEX 200')} {k.index.min().date()}~{k.index.max().date()} {len(k)}일, 장중수익 |r|>10% {(k.intra.abs()>0.10).sum()}건")
    print("   상위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in k.intra.nlargest(5).items()))
    print("   하위5일: " + ", ".join(f"{a.date()} {b:+.2%}" for a, b in k.intra.nsmallest(5).items()))

# 시퀀스(원본과 같게: 20일 창 안에 결측 없음)
X, Y, R, D, CODE, ROW = [], [], [], [], [], []
for code in NAMES:
    k = frames[code]; f = k[FEATS].values
    for i in range(SEQ - 1, len(k)):
        win = f[i - SEQ + 1: i + 1]
        if np.isnan(win).any() or np.isnan(k["intra"].iloc[i]): continue
        X.append(win); Y.append(int(k["intra"].iloc[i] > 0)); R.append(k["intra"].iloc[i]); D.append(k.index[i]); CODE.append(code); ROW.append(i)
X = np.array(X); Y = np.array(Y); R = np.array(R); D = pd.DatetimeIndex(D); CODE = np.array(CODE); nf = X.shape[2]
is_train = np.isin(CODE, list(TRAIN)); print(f"[시퀀스] {X.shape}")

pct = np.full(len(Y), np.nan); prob = np.full(len(Y), np.nan)
for yr in range(TEST_START, D.max().year + 1):
    te = np.where(D.year == yr)[0]; tr = np.where((D < pd.Timestamp(f"{yr}-01-01")) & is_train)[0]
    if len(te) == 0 or len(tr) < 1000: continue
    sc = StandardScaler().fit(X[tr].reshape(-1, nf))
    xtr = sc.transform(X[tr].reshape(-1, nf)).reshape(-1, SEQ, nf); xte = sc.transform(X[te].reshape(-1, nf)).reshape(-1, SEQ, nf)
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(xtr[:, -1, :], Y[tr])
    ptr = lr.predict_proba(xtr[:, -1, :])[:, 1]; pte = lr.predict_proba(xte[:, -1, :])[:, 1]
    pct[te] = np.searchsorted(np.sort(ptr), pte, side="right") / len(ptr); prob[te] = pte
    print(f"  {yr}년: 학습 {len(tr)} -> 예측 {len(te)}")

rows = []
for code in ETF:
    m = (CODE == code) & ~np.isnan(pct)
    k = frames[code]
    df = pd.DataFrame({"date": D[m], "code": code, "intra": R[m], "pct": pct[m], "prob": prob[m]})
    kk = k.reindex(df["date"])
    for c in ["vol10", "vol20", "vol40", "soxx_up200", "soxx_vol20", "gap", "us_SOXX"]: df[c] = kk[c].values
    df["mkt_intra"] = frames[MKT]["intra"].reindex(df["date"]).values
    # 확장 창 분위(그 전날까지, 250일 뒤부터): 변동성 상위 1/3(2/3 분위)·상위 1/2·상위 1/4
    for w in (10, 20, 40):
        v = k[f"vol{w}"]
        for nm, qq in (("3rd", 2 / 3), ("half", 0.5), ("quarter", 0.75)):
            th = v.expanding(250).quantile(qq).shift(1)
            df[f"hi{w}_{nm}"] = (kk[f"vol{w}"].values > th.reindex(df["date"]).values)
    rows.append(df)
panel = pd.concat(rows).sort_values(["code", "date"]).reset_index(drop=True)
US_END = px.index.max()
print(f"[미국 자료 끝 {US_END.date()}] 그 다음 날({(US_END + pd.Timedelta(days=1)).date()}) 뒤 한국 날짜는 미국 정보가 오래돼 제외: {(panel.date > US_END + pd.Timedelta(days=1)).sum()}행")
panel = panel[panel.date <= US_END + pd.Timedelta(days=1)].reset_index(drop=True)
panel.to_pickle(HERE / "results" / "panel.pkl")
# 시장·미국 점검용
frames[MKT][["intra"]].to_pickle(HERE / "results" / "mkt200.pkl")
print(f"\n[panel] {len(panel)}행, {panel.date.min().date()}~{panel.date.max().date()}")
