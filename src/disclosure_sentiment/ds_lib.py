# -*- coding: utf-8 -*-
"""S-005 공시 감성 + 주가 + 재무 결합 — 공통 코드

재사용: ml_tree_rank/tr_lib.py (M·E·CB·L·D, base_frame 주간 표본·feats_for·PRM·wf)
- 표본: 1-4 주간 표본(한국, 금요일, 거래대금 상위 500, 상장폐지 포함). 진입 = d+1 종가(1-3 fixed_label 규칙).
- 공시: cache/list 의 B(주요사항)·I(거래소) 목록 → 제목 사전 점수 → 접수일 ≤ d 만 특징에 사용
  (진입이 다음 거래일 종가라 d 장 마감 뒤 공시도 진입 전에 알려짐; 토·일 접수는 다음 거래일로 밀림)
- 재무: dart_fs 연간, Y년 값은 Y+1년 4월 1일부터. 시가총액은 d 이전 마지막 월말(D.load_mcap_kr).
- 목표: 5거래일 수익(d+1 → d+6 종가) 날짜별 순위 rk5, t1_5 = d+6.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "ml_tree_rank"))
import tr_lib as T  # noqa: E402

M, E, CB, L, D = T.M, T.E, T.CB, T.L, T.D
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"; CHART.mkdir(exist_ok=True)
WORK = HERE / "work"; WORK.mkdir(exist_ok=True)
LIST = HERE / "cache" / "list"

PRICE = T.feats_for("KR")
FIN = ["ep", "bm", "cfop", "roe", "opm", "sg", "accr", "lev"]
DISC = ["s5", "pos5", "neg5", "n5", "s21", "pos21", "neg21", "n21", "dil63"]


def p(s):
    print(s, flush=True)


# ---------------------------------------------------------------- 공시 제목 사전 (전략_명세.md, 결과 보기 전 확정)
POS = ["단일판매ㆍ공급계약체결", "단일판매·공급계약체결", "자기주식취득결정", "자기주식취득신탁계약체결", "주식소각결정",
       "무상증자결정", "현금ㆍ현물배당결정", "현금·현물배당결정", "주식분할결정", "특허권취득", "신규시설투자",
       "기술도입ㆍ이전ㆍ제휴", "기술도입·이전·제휴", "허가"]
NEG = ["유상증자결정", "유무상증자결정", "전환사채권발행결정", "신주인수권부사채권발행결정", "교환사채권발행결정", "감자결정",
       "자기주식처분결정", "공급계약해지", "횡령", "배임", "불성실공시법인", "관리종목지정", "상장적격성",
       "매매거래정지", "회생절차", "소송등의제기", "소송등의신청", "영업정지", "최대주주변경", "투자주의환기종목",
       "조회공시요구"]
DIL = ["유상증자결정", "유무상증자결정", "전환사채권발행결정", "신주인수권부사채권발행결정", "교환사채권발행결정"]


def clean_title(t):
    t = re.sub(r"\s+", "", str(t))
    t = re.sub(r"^(\[[^\]]*\])+", "", t)
    return t


def score_title(raw):
    """반환 (점수 −1/0/+1, 희석 여부, 사용 여부)"""
    raw = str(raw)
    if raw.startswith("[첨부정정]") or raw.startswith("[첨부추가]"):
        return 0, 0, 0
    t = clean_title(raw)
    if "무상증자결정" in t and "유무상" not in t:
        return 1, 0, 1
    dil = int(any(k in t for k in DIL))
    if "매매거래정지" in t and "해제" in t:
        return 0, 0, 1
    # 사전 점검 수정(12-19, 결과 보기 전): 반대 뜻·결과 미정 제목
    if "미지정" in t or "해제" in t or "취소" in t or "철회" in t:
        return 0, 0, 1
    if "소송" in t and ("제기" in t or "신청" in t):
        return -1, dil, 1
    if "소송" in t:
        return 0, dil, 1
    if "해지" in t and "공급계약해지" not in t:
        return 0, dil, 1
    if "감사" in t and any(k in t for k in ["의견거절", "부적정", "한정"]):
        return -1, dil, 1
    if any(k in t for k in NEG):
        return -1, dil, 1
    if any(k in t for k in POS):
        return 1, dil, 1
    return 0, dil, 1


def disc_table():
    """공시 목록 전체(B·I) → code, dt(접수일), title, s, dil, kind(정리한 제목)"""
    fn = WORK / "disc.pkl"
    fs = sorted(LIST.glob("[BI]_*.parquet"))
    if fn.exists() and pd.read_pickle(fn).attrs.get("nfiles") == len(fs):
        return pd.read_pickle(fn)
    d = pd.concat([pd.read_parquet(f).assign(ty=f.name[0]) for f in fs], ignore_index=True)
    d = d.drop_duplicates("rcept_no")
    d = d[d["stock_code"].fillna("").str.len() == 6].copy()
    sc = d["report_nm"].map(score_title)
    d["s"] = [x[0] for x in sc]
    d["dil"] = [x[1] for x in sc]
    d["use"] = [x[2] for x in sc]
    d = d[d["use"] == 1]
    d["dt"] = pd.to_datetime(d["rcept_dt"], format="%Y%m%d")
    d["kind"] = d["report_nm"].map(clean_title).str.replace(r"^주요사항보고서\((.*)\)$", r"\1", regex=True)
    out = d.rename(columns={"stock_code": "code"})[["code", "dt", "ty", "kind", "report_nm", "s", "dil", "rcept_no", "corp_cls"]]
    out = out.sort_values(["dt", "code"]).reset_index(drop=True)
    out.attrs["nfiles"] = len(fs)
    pd.to_pickle(out, fn)
    return out


def disc_daily(mk, disc):
    """거래일 × 종목 일별 합: 점수 합·좋은 수·나쁜 수·전체 수·희석 수 (접수일을 그날 또는 다음 거래일로)"""
    cidx = mk["C"].index
    cols = mk["C"].columns
    x = disc[disc["code"].isin(cols)].copy()
    pos = cidx.searchsorted(x["dt"].values)
    x = x[pos < len(cidx)]
    x["td"] = cidx[pos[pos < len(cidx)]]
    out = {}
    for k, v in {"s": x["s"], "pos": (x["s"] > 0).astype(float), "neg": (x["s"] < 0).astype(float),
                 "n": pd.Series(1.0, index=x.index), "dil": x["dil"].astype(float)}.items():
        g = pd.DataFrame({"td": x["td"], "code": x["code"], "v": v}).groupby(["td", "code"])["v"].sum().unstack()
        out[k] = g.reindex(index=cidx, columns=cols).fillna(0.0)
    return out


def disc_features(mk, dates, disc):
    """표본일 d 의 직전 5·21거래일(그날 포함) 합, 희석은 63거래일 여부. 공시 자료 시작(2015-01-05) 이후만 의미"""
    dd = disc_daily(mk, disc)
    dates = pd.DatetimeIndex(dates)
    f = {}
    for w in (5, 21):
        f[f"s{w}"] = dd["s"].rolling(w, min_periods=1).sum()
        f[f"pos{w}"] = dd["pos"].rolling(w, min_periods=1).sum()
        f[f"neg{w}"] = dd["neg"].rolling(w, min_periods=1).sum()
        f[f"n{w}"] = dd["n"].rolling(w, min_periods=1).sum()
    f["dil63"] = (dd["dil"].rolling(63, min_periods=1).sum() > 0).astype(float)
    out = [v.reindex(dates).stack().rename(k) for k, v in f.items()]
    X = pd.concat(out, axis=1)
    X.index.names = ["d", "code"]
    return X.reset_index()


# ---------------------------------------------------------------- 재무
def fin_features(mk, dates):
    import pymysql
    env = dict(l.strip().split("=", 1) for l in open(STRAT.parents[1] / "quant" / ".env", encoding="utf-8")
               if "=" in l and not l.startswith("#"))
    c = pymysql.connect(host=env["DB_HOST"], port=int(env["DB_PORT"]), user=env["DB_USER"], password=env["DB_PASSWORD"],
                        db=env["DB_NAME"], charset="utf8mb4")
    fs = pd.read_sql("select 종목코드 code, 계정 acc, 기준일 bd, 값 v from dart_fs", c)
    c.close()
    fs["bd"] = pd.to_datetime(fs["bd"])
    fs = fs[fs["bd"].dt.month == 12]
    w = fs.pivot_table(index=["code", "bd"], columns="acc", values="v", aggfunc="last").reset_index()
    w = w.sort_values(["code", "bd"])
    w["sales_prev"] = w.groupby("code")["sales"].shift(1)
    w["avail"] = pd.to_datetime((w["bd"].dt.year + 1).astype(str) + "-04-01")
    CF = mk["C"].ffill()
    me = D.month_ends(CF.index, "2000-01-01")
    mc = D.load_mcap_kr(me).reindex(CF.index).ffill()
    rows = []
    dates = pd.DatetimeIndex(dates)
    for d in dates:
        g = w[w["avail"] <= d].groupby("code").tail(1)
        g = g[g["bd"] >= d - pd.Timedelta(days=800)]
        m = mc.loc[d].reindex(g["code"]).values
        eq = g["equity"].values
        a = g["assets"].values
        r = pd.DataFrame({"d": d, "code": g["code"].values,
                          "ep": g["ni"].values / m, "bm": eq / m, "cfop": g["cfo"].values / m,
                          "roe": np.where(eq > 0, g["ni"].values / eq, np.nan),
                          "opm": g["op"].values / g["sales"].where(g["sales"] > 0).values,
                          "sg": g["sales"].values / g["sales_prev"].where(g["sales_prev"] > 0).values - 1,
                          "accr": (g["ni"].values - g["cfo"].values) / a,
                          "lev": g["liab"].values / a})
        rows.append(r)
    out = pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return out


# ---------------------------------------------------------------- 표본
def frame(start="2015-01-01"):
    fn = WORK / "frame.pkl"
    disc = disc_table()
    if fn.exists() and pd.read_pickle(fn).attrs.get("ndisc") == len(disc):
        return pd.read_pickle(fn)
    mk = M.market("KR")
    df = T.base_frame(mk)
    df = df[df["d"] >= start].reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(df["d"].unique()))
    # 5일 목표: d+1 종가 → d+6 종가
    CF = mk["C"].ffill().astype("float64")
    cidx = CF.index
    pos = cidx.get_indexer(dates)
    r5 = (CF.shift(-6) / CF.shift(-1) - 1).iloc[pos]
    r5.index = dates
    lab = r5.stack().rename("ret5").reset_index().rename(columns={"level_0": "d", "level_1": "code"})
    lab.columns = ["d", "code", "ret5"]
    t1 = pd.Series(cidx[np.minimum(pos + 6, len(cidx) - 1)], index=dates)
    df = df.merge(lab, on=["d", "code"], how="left")
    df["t1_5"] = df["d"].map(t1)
    Xd = disc_features(mk, dates, disc)
    Xf = fin_features(mk, dates)
    df = df.merge(Xd, on=["d", "code"], how="left").merge(Xf, on=["d", "code"], how="left")
    for k in DISC:
        df[k] = df[k].fillna(0.0)
    # 재무 특징은 날짜별 백분위(가격 특징과 같은 규칙), 결측은 그대로(LightGBM 이 처리)
    for k in FIN:
        df[k + "_raw"] = df[k]
        df[k] = df.groupby("d")[k].rank(pct=True)
    df["rk5"] = df.groupby("d")["ret5"].rank(pct=True)
    df.attrs["ndisc"] = len(disc)
    pd.to_pickle(df, fn)
    return df


# ---------------------------------------------------------------- 모델·평가
def wf5(df, feats, years=range(2017, 2027), target="rk5", prm=None, seeds=(0,)):
    """5일 목표 walk-forward(해마다 확장 창, 학습 표본 t1 < 검증 시작 − 5거래일). 시드 평균"""
    mk = M.market("KR")
    d2 = df.dropna(subset=[target]).copy()
    d2["t1"] = d2["t1_5"] if target == "rk5" else d2["t1"]
    preds = []
    for s in seeds:
        pr = T.wf(d2, feats, "reg", mk["C"].index, years=years, start="2015-01-01", prm=dict(prm or {}, random_state=s),
                  target=target)
        preds.append(pr["p"].values)
    out = d2[["d", "code", "ret", "rk", "ret5", "rk5", "t1"]].reset_index(drop=True)
    out["p"] = np.nanmean(np.vstack(preds), axis=0)
    return out[out["p"].notna()].reset_index(drop=True)


def week_ic(pr, target="ret5"):
    ic = pr.groupby("d").apply(lambda g: g["p"].rank().corr(g[target].rank()) if len(g) > 20 else np.nan).dropna()
    return ic


def ic_stats(ic):
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic))


def weights_weekly(pr, q=0.1, buffer=None, every=1):
    """매주(every=2 면 격주) 상위 q 동일가중, buffer 면 보유 종목이 상위 buffer 안이면 유지"""
    ds = sorted(pr["d"].unique())[::every]
    mm = pr[pr["d"].isin(ds)]
    return CB.weights_from(mm, q=q, buffer=buffer)


_MK = {}


def mkt():
    if "KR" not in _MK:
        _MK["KR"] = M.market("KR")
    return _MK["KR"]


_EW = {}


def ew_ret(start):
    if start not in _EW:
        _EW[start] = CB.ew_ret(mkt(), start)
    return _EW[start]


def evaluate(pr, tag, q=0.1, buffer=None, every=1, cost_mult=1.0, seg=None):
    """반환 지표 dict. seg=('2017-01-01','2022-01-01') 처럼 주면 그 구간 일간 수익만으로 지표"""
    mk = mkt()
    W, WS = weights_weekly(pr, q=q, buffer=buffer, every=every)
    Rr = mk["R"].astype("float64").fillna(0.0)
    end = pr["d"].max() + pd.Timedelta(days=10)
    res = E.backtest(Rr, mk["rf"], W, cost=mk["cost"] * cost_mult, end=end)
    r = res["ret"]
    ew = ew_ret(pd.Timestamp(pr["d"].min()))
    if seg is not None:
        m = (r.index >= seg[0]) & (r.index < seg[1])
        r = r[m]
        ti = res["turn"].index
        turn, trades = res["turn"][(ti >= seg[0]) & (ti < seg[1])], res["trades"]
    else:
        turn, trades = res["turn"], res["trades"]
    met = E.metrics(r, mk["rf"], bench=mk["bench"], turn=turn, trades=trades, name=tag)
    a, t = L.alpha_vs(r, ew.reindex(r.index).fillna(0.0), mk["rf"])
    met.update({"설정": tag, "동일가중 대비 알파": a, "동일가중 대비 t": t})
    return met, r


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(252)


# ---------------------------------------------------------------- 보완용 변형
def disc_var(df, disc, prefix, sub=None, kinds=None):
    """공시 부분집합으로 특징을 새로 만들어 df 에 붙임.
    sub: disc 를 거르는 bool Series(예: 정정 제외) / kinds: {이름: 제목에 들어갈 글자 목록} → 종류별 직전 21거래일 건수"""
    mk = mkt()
    dates = pd.DatetimeIndex(sorted(df["d"].unique()))
    x = disc if sub is None else disc[sub]
    new = []
    if kinds is None:
        X = disc_features(mk, dates, x)
        X = X.rename(columns={k: prefix + k for k in DISC})
        new = [prefix + k for k in DISC]
    else:
        cidx = mk["C"].index
        cols = mk["C"].columns
        y = x[x["code"].isin(cols)].copy()
        ps = cidx.searchsorted(y["dt"].values)
        y = y[ps < len(cidx)]
        y["td"] = cidx[ps[ps < len(cidx)]]
        parts = []
        for nm, keys in kinds.items():
            m = y["kind"].apply(lambda t: any(k in t for k in keys))
            g = y[m].groupby(["td", "code"]).size().unstack().reindex(index=cidx, columns=cols).fillna(0.0)
            parts.append(g.rolling(21, min_periods=1).sum().reindex(dates).stack().rename(prefix + nm))
            new.append(prefix + nm)
        X = pd.concat(parts, axis=1)
        X.index.names = ["d", "code"]
        X = X.reset_index()
    out = df.drop(columns=[c for c in new if c in df.columns]).merge(X, on=["d", "code"], how="left")
    for c in new:
        out[c] = out[c].fillna(0.0)
    return out, new


def apply_filter(pr, df, cols=("neg21", "dil63")):
    """나쁜 공시 거름: 해당 특징이 0보다 큰 종목은 상위 매수 후보에서 뺌(예측을 최하로)"""
    m = pr[["d", "code"]].merge(df[["d", "code"] + list(cols)], on=["d", "code"], how="left")
    bad = (m[list(cols)].fillna(0) > 0).any(axis=1).values
    out = pr.copy()
    out.loc[bad, "p"] = -1e9
    return out


def deflated(r, srd_trials, n):
    sys.path.insert(0, str(STRAT / "lstm_stable"))
    from lib import deflated_sharpe
    ex = (r - mkt()["rf"].reindex(r.index).fillna(0))
    return deflated_sharpe(ex, np.asarray(srd_trials), n)
