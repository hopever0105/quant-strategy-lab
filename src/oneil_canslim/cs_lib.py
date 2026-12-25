# -*- coding: utf-8 -*-
"""윌리엄 오닐 CAN SLIM - 공용 모듈

시세·유니버스·백테스트 엔진·성과지표는 dual_momentum(data/engine/setup) 그대로(원본 수정 없음).
- 한국: quant/ohlc_panel.load() 수정주가(상장폐지 포함), 월말 시가총액 상위 500(60일 평균 거래대금 1억 원 이상), 우선주·스팩 제외.
- 미국: us_price 수정종가, 60일 평균 거래대금 상위 1,000·주가 $5 이상(상장폐지 빠짐 → 생존편향).
- 월말 리밸런싱: 신호는 리밸런싱 전날(s) 종가까지 아는 값, 체결은 리밸런싱일(t) 종가. 비용 편도 한국 0.25%·미국 0.10%.

CAN SLIM 규칙화 (기본)
- C 최근 분기 순이익 전년 같은 분기 대비 +25% 이상, 두 분기 모두 흑자
- A 연간 순이익 4개 회계연도 연속 증가(3번 증가)·모두 흑자 + 3년 연평균 증가율 25% 이상
- N 종가가 52주(252일) 최고 종가의 85% 이상(신고가 근처)
- S 최근 50일 상승일 거래대금 합 ÷ 하락일 거래대금 합 ≥ 1.0 (매집)
- L 상대강도 = 0.4×3개월 + 0.2×6개월 + 0.2×9개월 + 0.2×12개월 수익, 유니버스 안 백분위 80 이상
- I 기관 보유 자료 없음 → 유니버스(시총·거래대금 상위)로만 대신함
- M 지수(코스피·SPY) 종가가 200일 이동평균 위일 때만 보유, 아래면 전부 현금
- 비중: 통과 종목을 상대강도 순으로 최대 20개, 한 종목 비중 = 1/max(종목 수, 10) (10개 미만이면 남는 자리는 현금)
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
DM = STRAT / "dual_momentum"
sys.path.insert(0, str(DM))
import data as D  # noqa: E402
import engine as E  # noqa: E402
import setup as SU  # noqa: E402

sys.path.insert(0, str(HERE))
import cs_data as F  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)

START = {"KR_LONG": "2017-04-01", "KR": "2019-05-01", "US": "2011-01-01", "KRALL": "2019-05-01", "KRALL_LONG": "2017-04-01"}


# ------------------------------------------------------------------ 진행 기록(규칙 8)
def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-14 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/oneil_canslim |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    p = HERE / "진행기록.md"
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


# ------------------------------------------------------------------ 시장 자료
def ctx(mkt):
    """mkt: 'KR' 시총 상위 500 / 'KRALL' 한국 전 종목(60일 평균 거래대금 1억 원 이상, 시총 상위 5,000) / 'US' 상위 1,000"""
    fn = WORK / f"ctx_{mkt}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    c = SU.kr_ctx() if mkt.startswith("KR") else SU.us_ctx()
    if mkt == "KRALL":
        c["top"] = 5000
        c["name"] = "한국전체"
    pp_uni = E.universe(c["c"], c["amt"], c["rebal"], c["top"], lookback=252, exclude=c["exclude"], extra=c["extra"],
                        size=c.get("size"), min_adv=c.get("min_adv", 0.0))
    c["uni"] = pp_uni
    cols = sorted(set().union(*[set(u) for u in pp_uni.values()]))
    for k in ("c", "cf", "r", "amt"):
        c[k] = c[k][cols]
    if "extra" in c and c["extra"] is not None:
        c["extra"] = None
    if "size" in c and c["size"] is not None:
        c["size"] = c["size"].reindex(columns=cols)
    pd.to_pickle(c, fn)
    return c


def signal_days(c, rebal):
    """리밸런싱일 t 의 바로 전 거래일 s"""
    idx = c["c"].index
    pos = idx.get_indexer(pd.DatetimeIndex(rebal))
    return pd.DatetimeIndex([idx[max(p - 1, 0)] for p in pos])


def tech(c):
    """날짜×종목 기술 지표(그날 종가까지)"""
    fn = WORK / f"tech_{c['name']}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    cf = c["cf"]
    ret = lambda n: cf / cf.shift(n) - 1
    rs = 0.4 * ret(63) + 0.2 * ret(126) + 0.2 * ret(189) + 0.2 * ret(252)
    hi = cf.rolling(252, min_periods=200).max()
    near = cf / hi
    r1 = cf.pct_change(fill_method=None)
    a = c["amt"].where(c["c"].notna(), 0.0).fillna(0.0)
    up = (a * (r1 > 0)).rolling(50, min_periods=30).sum()
    dn = (a * (r1 < 0)).rolling(50, min_periods=30).sum()
    ud = up / dn.where(dn > 0)
    mom = cf.shift(21) / cf.shift(252) - 1
    vol60 = np.log(cf).diff().rolling(60, min_periods=40).std() * np.sqrt(252)
    # 거래대금 증가: 최근 50일 평균 / 이전 200일 평균
    adv50 = a.rolling(50, min_periods=30).mean()
    adv200 = a.shift(50).rolling(200, min_periods=120).mean()
    T = dict(rs=rs, near=near, ud=ud, mom=mom, vol60=vol60, advr=adv50 / adv200.where(adv200 > 0),
             r63=ret(63), r252=ret(252))
    pd.to_pickle(T, fn)
    return T


def index_regime(c, ma=200):
    k = c["idx"].ffill()
    return k > k.rolling(ma, min_periods=ma).mean()


def fund(c, kind, nyears=4):
    """재무 지표를 신호일(s)에 맞춰 계산 → 리밸런싱일(t) 인덱스로. kind: 'q' 분기 / 'a' 연간"""
    fn = WORK / f"fund_{c['name']}_{kind}{nyears if kind == 'a' else ''}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    rebal = pd.DatetimeIndex(c["rebal"])
    sdays = signal_days(c, rebal)
    codes = c["c"].columns
    if c["name"].startswith("한국"):
        src = F.kr_quarterly() if kind == "q" else F.kr_annual()
    else:
        src = F.us_quarterly() if kind == "q" else F.us_annual()
    src = src[src["code"].isin(set(codes))]
    if kind == "q":
        src = src[src["pend"] < src["avail"]]
        out = F.quarterly_at(src, sdays)
    else:
        out = F.annual_at(src, sdays, nyears=nyears)
    m = dict(zip(sdays, rebal))
    for k, v in out.items():
        if len(v):
            v.index = v.index.map(m)
            out[k] = v.reindex(index=rebal, columns=codes)
        else:
            out[k] = pd.DataFrame(index=rebal, columns=codes, dtype=float)
    pd.to_pickle(out, fn)
    return out


def at_s(df, c, rebal):
    """날짜×종목 지표의 신호일 값을 리밸런싱일 인덱스로"""
    s = signal_days(c, rebal)
    x = df.reindex(s)
    x.index = pd.DatetimeIndex(rebal)
    return x


# ------------------------------------------------------------------ 조건과 선택
DEF = dict(c_g=0.25, a_cagr=0.25, a_up=True, near=0.85, ud=1.0, rs_pct=0.80, maxn=20, minn=10, ma=200,
           use=("C", "A", "N", "S", "L", "M"), roe=None, accel=False, qage=200, ny=4)


def conditions(c, rebal, P=None, Fq=None, Fa=None, T=None):
    P = {**DEF, **(P or {})}
    rebal = pd.DatetimeIndex(rebal)
    T = T or tech(c)
    rs = at_s(T["rs"], c, rebal)
    near = at_s(T["near"], c, rebal)
    ud = at_s(T["ud"], c, rebal)
    cond, U = {}, {}
    for t in rebal:
        U[t] = c["uni"][t]
    # 유니버스 안 상대강도 백분위
    rsp = pd.DataFrame(index=rebal, columns=rs.columns, dtype=float)
    for t in rebal:
        u = U[t]
        rsp.loc[t, u] = rs.loc[t, u].rank(pct=True)
    cond["L"] = rsp >= P["rs_pct"]
    cond["N"] = near >= P["near"]
    cond["S"] = ud >= P["ud"]
    if "C" in P["use"]:
        Fq = Fq or fund(c, "q")
        qok = (Fq["qg"] >= P["c_g"]) & (Fq["qpos"] == 1) & (Fq["qage"] <= P["qage"])
        if P["accel"]:
            qok &= Fq["qg"] > Fq["qg2"]
        cond["C"] = qok
    if "A" in P["use"]:
        Fa = Fa or fund(c, "a", P["ny"])
        aok = Fa["a_cagr"] >= P["a_cagr"]
        if P["a_up"]:
            aok &= Fa["a_up"] == 1
        if P["roe"] is not None:
            aok &= Fa["roe"] >= P["roe"]
        cond["A"] = aok
    mk = index_regime(c, P["ma"])
    mk = mk.reindex(signal_days(c, rebal)).fillna(False)
    mk.index = rebal
    cond["M"] = mk
    return cond, rsp, U


def select(c, rebal, P=None, cond=None, rsp=None, U=None, score=None, extra=None):
    """반환: W(dict t -> Series), npass(Series t -> 통과 수)"""
    P = {**DEF, **(P or {})}
    if cond is None:
        cond, rsp, U = conditions(c, rebal, P)
    W, npass = {}, {}
    for t in pd.DatetimeIndex(rebal):
        u = U[t]
        ok = pd.Series(True, index=u)
        for k in P["use"]:
            if k == "M":
                continue
            ok &= cond[k].loc[t].reindex(u).fillna(False).astype(bool)
        if extra is not None:
            ok &= extra.loc[t].reindex(u).fillna(False).astype(bool)
        names = ok[ok].index
        npass[t] = len(names)
        if "M" in P["use"] and not bool(cond["M"].loc[t]):
            W[t] = pd.Series(dtype=float)
            continue
        sc = (rsp if score is None else score).loc[t, names].astype(float).dropna()
        top = sc.nlargest(P["maxn"]).index
        if len(top) == 0:
            W[t] = pd.Series(dtype=float)
            continue
        W[t] = pd.Series(1.0 / max(len(top), P["minn"]), index=top)
    return W, pd.Series(npass)


def run(c, W, cost=None, name=""):
    cost = c["cost"] if cost is None else cost
    bt = E.backtest(c["r"], c["rf_d"], W, cost=cost, end=c["end"])
    m = E.metrics(bt["ret"], c["rf_d"], c["bench"], bt["turn"], bt["trades"], name=name)
    m["평균 보유 수"] = float(bt["n"].mean())
    m["현금 달 비율"] = float((bt["n"] == 0).mean())
    return bt, m


def rebal_from(c, key):
    return [t for t in c["rebal"] if t >= pd.Timestamp(START[key])]


def ew_universe(c, rebal):
    return {t: pd.Series(1.0 / len(c["uni"][t]), index=c["uni"][t]) for t in rebal}


def fmt(m):
    keys = ["연수익(CAGR)", "최대낙폭", "샤프", "변동성", "연 회전율(편도)", "거래 수", "월 초과 평균(연)", "알파(연)", "알파 t",
            "베타", "이긴 해", "평균 보유 수", "현금 달 비율"]
    o = []
    for k in keys:
        v = m.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            o.append(f"{k} {v}")
        elif k in ("샤프", "알파 t", "베타", "평균 보유 수"):
            o.append(f"{k} {v:.2f}")
        elif k == "거래 수":
            o.append(f"{k} {v}")
        else:
            o.append(f"{k} {v:.1%}")
    return " | ".join(o)
