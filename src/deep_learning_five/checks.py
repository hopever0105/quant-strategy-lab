# -*- coding: utf-8 -*-
"""딥러닝 다섯 모델 묶음 보고서 전 추가 점검. 신경망은 다시 학습하지 않고 다섯 폴더 work/ 의 저장된 예측만 쓴다.
 A <시장>  하위 10% 제외(월간, 비용 뒤)를 같은 엔진으로 다시 돌려 '20일 저변동 단독'과 월 수익을 짝지어 비교 + 겹치지 않는 월말 순위 상관 t
 B <시장>  교체 주를 바꿔 보기(그 달 첫째~넷째 표본 주)
 D         한국 거래대금 고름: 창 길이 20~250일, 저변동·LightGBM 에 더했을 때
 E         200일선 ±2% 띠: S&P 500 지수 1971~, 다른 나라 지수, 2008년 빼기
 F         코스피 2026-07-31 +17.9% 를 종목 시세로 확인
실매매 없음. KRX 요청 없음.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ST = HERE.parent
sys.path.insert(0, str(ST / "deep_learning_five/dl_candle_cnn"))
sys.stdout.reconfigure(encoding="utf-8")
RES, WORK = HERE / "results", HERE / "work"
START = pd.Timestamp("2005-01-01")
job = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "KR"
IG, LS, CC, LV = (ST / d / "work" for d in ("deep_learning_five/dl_indicator_grid", "deep_learning_five/lstm_rank", "deep_learning_five/dl_candle_cnn", "deep_learning_five/lstm_vol"))
PRED = {"그림 CNN": CC / "pred_r1_y21_{}.pkl", "지표 CNN": IG / "pred_base_{}.pkl", "지표 CNN 날짜섞음": IG / "pred_r1_shuf_{}.pkl",
        "로지스틱 15": IG / "pred_logit15_{}.pkl", "로지스틱 225": IG / "pred_logit225_{}.pkl", "다층 신경망": IG / "pred_mlp225_{}.pkl",
        "LSTM": LS / "pred_base_{}.pkl", "LSTM 날짜섞음": LS / "pred_r1_shuf_{}.pkl", "요약값 로지스틱": LS / "pred_logitseq_{}.pkl",
        "LSTM 변동성": LV / "pred_base_{}.pkl", "LightGBM": IG / "pred_lgbm_{}.pkl"}


def sv(d, f, idx=False):
    d.to_csv(RES / f, index=idx, encoding="utf-8-sig")
    print("\n" + f + "\n" + d.round(4).to_string())


def nw(x, k=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    e = x - x.mean(); n = len(x); v = e @ e / n
    for j in range(1, k + 1):
        v += 2 * (1 - j / (k + 1)) * (e[j:] @ e[:-j]) / n
    return x.mean(), x.mean() / np.sqrt(v / n)


def setup():
    import cc_lib as C
    import eval_common as EC
    mk = EC.mk_of(name)
    return C, EC, mk, EC._META[name], C.next_day_map(mk)


def load(tag, meta):
    if tag == "20일 저변동":
        pr = meta[["d", "code", "ret21"]].copy(); pr["p"] = -meta["vol20"]
    else:
        pr = pd.read_pickle(str(PRED[tag]).format(name)).rename(columns={"pv": "p"})[["d", "code", "p"]]
        pr = pr.merge(meta[["d", "code", "ret21"]], on=["d", "code"], how="left")
        if tag == "LSTM 변동성":
            pr["p"] = -pr["p"]
    return pr[(pr["d"] >= START) & pr["p"].notna()].reset_index(drop=True)


def bt(C, mk, nd, pr, q=0.9, buffer=None):
    W, _ = C.weights(pr, q=q, buffer=buffer, freq="M", nd=nd)
    res = C.E.backtest(mk["R"].astype("float64").fillna(0.0), mk["rf"], W, cost=mk["cost"], end=mk["U"].index[-1])
    r = res["ret"]
    return r[r.index >= min(W)]


def mon(r):
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


if job == "A":
    C, EC, mk, meta, nd = setup()
    out, rows = {}, []
    for t in ["20일 저변동"] + list(PRED):
        pr = load(t, meta)
        out[t] = bt(C, mk, nd, pr)
        g = pr.dropna(subset=["ret21"])
        last = g.groupby(g["d"].dt.to_period("M"))["d"].transform("max")
        ic = g[g["d"] == last].groupby("d").apply(lambda x: x["p"].rank().corr(x["ret21"].rank()))
        rows.append({"시장": name, "모델": t, "월말 순위상관": ic.mean(), "월말 t": nw(ic)[1], "플러스 달": (ic > 0).mean()})
        print(name, t, flush=True)
    D = pd.DataFrame(out).dropna()
    D["동일가중"] = EC.ew_of(name, START).reindex(D.index)
    D.to_pickle(WORK / f"A_{name}.pkl")
    M = D.apply(mon)
    a = pd.DataFrame(rows).set_index("모델")
    for t in a.index:
        c = (1 + D[t]).cumprod()
        a.loc[t, "연수익"] = c.iloc[-1] ** (252 / len(c)) - 1
        a.loc[t, "낙폭"] = (c / c.cummax() - 1).min()
        x, tt = nw(M[t] - M["동일가중"])
        a.loc[t, "동일가중 대비 연"], a.loc[t, "동일가중 대비 t"] = x * 12, tt
        x, tt = nw(M[t] - M["20일 저변동"]) if t != "20일 저변동" else (0, np.nan)
        a.loc[t, "저변동 대비 연"], a.loc[t, "저변동 대비 t"] = x * 12, tt
    sv(a.reset_index(), f"A_저변동대비_{name}.csv")

if job == "B":
    C, EC, mk, meta, nd = setup()
    rows = []
    for t in ["20일 저변동", "그림 CNN", "지표 CNN", "LSTM"]:
        pr = load(t, meta)
        ds = pd.Series(sorted(pr["d"].unique()))
        k = ds.groupby(ds.dt.to_period("M")).cumcount() + 1
        for w in (1, 2, 3, 4):
            r = bt(C, mk, nd, pr[pr["d"].isin(ds[k == w])])
            e = EC.ew_of(name, START).reindex(r.index)
            x, tt = nw(mon(r) - mon(e))
            rows.append({"시장": name, "모델": t, "교체 주": w, "연수익": (1 + r).prod() ** (252 / len(r)) - 1, "동일가중 대비 연": x * 12, "t": tt})
    sv(pd.DataFrame(rows), f"B_교체주_{name}.csv")

if job == "D":
    C, EC, mk, meta, nd = setup()
    Cp = mk["C"].astype("float64")
    A = mk["AMT"].where(Cp.notna() & (mk["AMT"] > 0))
    dates = pd.DatetimeIndex(sorted(meta["d"].unique()))
    last = pd.DatetimeIndex(pd.Series(dates).groupby(dates.to_period("M")).max().values)
    b = meta[["d", "code", "ret21", "vol20", "r20", "r5"]].copy()
    b = b[b["d"].isin(last)]
    NS = (20, 40, 60, 90, 120, 250)
    add = {"max20": mk["R"].astype("float64").rolling(20, min_periods=15).max(), "lvl": np.log(A.rolling(20, min_periods=15).mean())}
    for n in NS:
        add[f"ev{n}"] = A.rolling(n, min_periods=int(n * .75)).mean() / A.rolling(n, min_periods=int(n * .75)).max()
    for k, P in add.items():
        s = P.reindex(last).stack().rename(k).reset_index()
        s.columns = ["d", "code", k]
        b = b.merge(s, on=["d", "code"], how="left")
    rows, ctl = [], ["vol20", "r20", "r5", "max20", "lvl"]
    for n in NS:
        cf = {}
        for d, g in b.dropna(subset=["ret21", f"ev{n}"] + ctl).groupby("d"):
            if len(g) < 100:
                continue
            R = g[["ret21", f"ev{n}"] + ctl].rank(pct=True).values - .5
            cf[d] = np.linalg.lstsq(np.c_[np.ones(len(R)), R[:, 1:]], R[:, 0], rcond=None)[0][1]
        cf = pd.Series(cf)
        rows.append({"창": n, "계수": cf.mean(), "t": nw(cf)[1], "앞 t(~2012)": nw(cf[:"2012"])[1], "뒤 t(2013~)": nw(cf["2013":])[1], "달": len(cf)})
    sv(pd.DataFrame(rows), "D_고름_창길이.csv")
    lg = pd.read_pickle(str(PRED["LightGBM"]).format(name))[["d", "code", "p"]].rename(columns={"p": "lgb"})
    b = b.merge(lg, on=["d", "code"], how="left")
    b = b[b["d"] >= START].reset_index(drop=True)
    rk = lambda s: s.groupby(b["d"]).rank(pct=True)
    S = {"LightGBM": b["lgb"], "LightGBM + 고름 25%": .75 * rk(b["lgb"]) + .25 * rk(b["ev60"]), "LightGBM + 고름 50%": rk(b["lgb"]) + rk(b["ev60"]),
         "저변동": -b["vol20"], "저변동 + 고름": rk(-b["vol20"]) + rk(b["ev60"])}
    out = {}
    for k, s in S.items():
        pr = b[["d", "code"]].assign(p=s).dropna().reset_index(drop=True)
        out[k + " 상위10"], out[k + " 하위10제외"] = bt(C, mk, nd, pr, .1, .3), bt(C, mk, nd, pr)
    M = pd.DataFrame({k: mon(v) for k, v in out.items()}).dropna()
    e = mon(EC.ew_of(name, START)).reindex(M.index)
    rows = []
    for k in M:
        base = ("LightGBM" if k.startswith("Light") else "저변동") + (" 상위10" if "상위10" in k else " 하위10제외")
        x, t = nw(M[k] - e)
        y, u = nw(M[k] - M[base]) if k != base else (0, np.nan)
        rows.append({"설정": k, "연수익": (1 + M[k]).prod() ** (12 / len(M)) - 1, "동일가중 대비 연": x * 12, "t": t, "원래 모델 대비 연": y * 12, "원래 모델 대비 t": u})
    sv(pd.DataFrame(rows), "D_고름_더하기.csv")

if job == "E":
    import FinanceDataReader as fdr
    IDX = {"미국 S&P 500": "^GSPC", "일본 닛케이": "^N225", "독일 DAX": "^GDAXI", "영국 FTSE": "^FTSE", "홍콩 항셍": "^HSI", "한국 코스피": "^KS11"}
    f = WORK / "idx.pkl"
    if f.exists():
        P = pd.read_pickle(f)
    else:
        P = {k: fdr.DataReader("YAHOO:" + v, "1971-01-01")["Close"].dropna() for k, v in IDX.items()}
        pd.to_pickle(P, f)
    rows = []
    for k, p in P.items():
        p = p[p > 0]
        r, ma = p.pct_change().fillna(0), p.rolling(200).mean()
        w = pd.Series(np.nan, index=p.index)
        w[p > ma * 1.02], w[p < ma * .98] = 1, 0
        w = w.ffill()
        s200 = (p > ma).astype(float).where(ma.notna())
        z0 = p.index[-1]
        for lab, a, z in (("전체", p.index[250], z0), ("2004년까지", p.index[250], pd.Timestamp("2004-12-31")), ("2005년부터", pd.Timestamp("2005-01-01"), z0)):
            m = (p.index >= a) & (p.index <= z)
            for rule, ww in (("보유", pd.Series(1.0, index=p.index)), ("200일선", s200), ("±2% 띠", w)):
                h = ww.shift(2).fillna(0)
                x = (h * r - h.diff().abs().fillna(0) * .0005)[m]
                c = (1 + x).cumprod()
                y = x[x.index.year != 2008]
                rows.append({"지수": k, "기간": lab, "시작": str(a.date()), "규칙": rule, "연수익": c.iloc[-1] ** (252 / len(x)) - 1, "변동성": x.std() * 252 ** .5,
                             "낙폭": (c / c.cummax() - 1).min(), "샤프": x.mean() / x.std() * 252 ** .5, "2008 뺀 샤프": y.mean() / y.std() * 252 ** .5,
                             "비중": h[m].mean(), "연 교체": h.diff().abs()[m].sum() / (len(x) / 252)})
    sv(pd.DataFrame(rows), "E_200일선_다른자료.csv")

if job == "F":
    C, EC, mk, meta, nd = setup()
    mc = pd.read_pickle(ST / "dual_momentum" / "work" / "mcap_kr.pkl")
    mc.index = pd.to_datetime(mc.index)
    R = mk["R"].astype("float64")
    w = mc[mc.index < "2026-07-20"].iloc[-1]
    rows = []
    for d in ("2026-03-04", "2026-07-28", "2026-07-31", "2026-08-03"):
        x = R.loc[d]
        c = x.dropna().index.intersection(w.dropna().index)
        u = mk["U"].loc[:d].iloc[-1].astype(bool)
        rows.append({"날짜": d, "코스피": mk["bench"][d], "시총가중(전 종목)": (x[c] * w[c]).sum() / w[c].sum(), "동일가중(유니버스)": x[u].mean(),
                     "삼성전자": x.get("005930"), "SK하이닉스": x.get("000660")})
    sv(pd.DataFrame(rows), "F_코스피급등일.csv")

if job == "G":
    C, EC, mk, meta, nd = setup()
    p5 = pd.read_pickle(IG / f"pred_brain_{name}.pkl")[["d", "code", "p"]].rename(columns={"p": "five"})
    cp = mk["C"].astype("float64").ffill()
    dates = pd.DatetimeIndex(sorted(meta["d"].unique()))
    s = (cp / cp.rolling(200, min_periods=150).mean() - 1).reindex(dates).stack().rename("d200").reset_index()
    s.columns = ["d", "code", "d200"]
    b = meta[["d", "code", "ret21", "vol20"]].merge(p5, on=["d", "code"]).merge(s, on=["d", "code"], how="left")
    b = b[b["d"] >= START].reset_index(drop=True)
    rk = lambda x: x.groupby(b["d"]).rank(pct=True)
    S = {"5항 수식": b["five"], "저변동 + 200일선 이격": rk(-b["vol20"]) + rk(b["d200"]), "200일선 이격": b["d200"], "20일 저변동": -b["vol20"]}
    ds = pd.Series(sorted(b["d"].unique()))
    k = ds.groupby(ds.dt.to_period("M")).cumcount() + 1
    rows = []
    for lab, sc in S.items():
        for w in ("마지막", 1, 2, 3, 4):
            pr = b[["d", "code"]].assign(p=sc).dropna()
            pr = pr if w == "마지막" else pr[pr["d"].isin(ds[k == w])]
            r = bt(C, mk, nd, pr.reset_index(drop=True), .1, .3)
            M = mon(r) - mon(EC.ew_of(name, START).reindex(r.index))
            c = (1 + r).cumprod()
            x, t = nw(M)
            y, u = nw(M["2013":])
            rows.append({"규칙": lab, "교체 주": w, "연수익": c.iloc[-1] ** (252 / len(r)) - 1, "낙폭": (c / c.cummax() - 1).min(), "동일가중 대비 연": x * 12, "t": t, "2013~ 연": y * 12, "2013~ t": u})
    sv(pd.DataFrame(rows), "G_5항수식.csv")
