# -*- coding: utf-8 -*-
"""볼린저밴드 하단 평균회귀 (200일선 위 종목만) - 데이터 준비·신호·백테스트·횡단면 검사

데이터는 dual_momentum 폴더의 data.py·setup.py 를 그대로 불러 쓴다(KRX 요청 없음).
- 국내: quant/ohlc_panel.load() → 수정종가·거래대금, 월말 시가총액 상위 500(60일 평균 거래대금 1억 원 이상), 우선주·스팩 제외, 상장폐지 포함
- 미국: MySQL us_price(ETF 제외), 60일 평균 거래대금 상위 1,000·주가 $5 이상. 상장폐지 종목이 빠져 있어 생존편향 있음

신호(날짜 t 종가까지 아는 값만)
- 중심선 MA20, 표준편차 SD20(20일), z = (종가 − MA20) / SD20
- 진입 후보: 유니버스 안 + 종가 > MA200 + z < −k (기본 k = 2, 즉 볼린저 하단 아래 마감)
- 진입: 신호 다음 날(t+1) 종가에 매수, 수익은 t+2 부터
- 청산: z ≥ 청산선(기본 0 = 중심선 회복) 신호가 나면 다음 날 종가에 매도, 또는 보유 H 거래일이 차면 그날 종가에 매도
- 비중: 자리 K 개, 한 자리 1/K(빈자리는 현금, 무위험 금리). 후보가 빈자리보다 많으면 z 가 낮은(더 많이 빠진) 순
- 비용: 사고판 금액 × 편도 비용률(국내 0.25%, 미국 0.10%), 그다음 날 수익에서 뺌
- 보유 중 비중은 매일 1/K 로 둔다(가격 흐름에 따른 비중 변화는 무시, 그 재조정 비용은 계산하지 않음)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DM = HERE.parent / "dual_momentum"
sys.path.insert(0, str(DM))
import data as D      # noqa: E402
import engine as E    # noqa: E402
import setup as S     # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 준비
def market(name):
    """반환 dict: C(종가, 거래 안 한 날 NaN), CF(앞값 채움), R(일간수익), U(일별 유니버스 bool), rf, bench, idx, cost"""
    fn = WORK / f"mk_{name}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    ctx = S.kr_ctx() if name == "KR" else S.us_ctx()
    uni = E.universe(ctx["c"], ctx["amt"], ctx["rebal"], ctx["top"], lookback=252,
                     exclude=ctx["exclude"], extra=ctx["extra"], size=ctx.get("size"), min_adv=ctx.get("min_adv", 0.0))
    cols = sorted(set().union(*[set(u) for u in uni.values()]))
    start = ctx["rebal"][0]
    idx = ctx["c"].index
    idx = idx[idx >= start - pd.Timedelta(days=400)]
    C = ctx["c"].loc[idx, cols].astype("float32")
    R = ctx["r"].loc[idx, cols].astype("float32")
    U = pd.DataFrame(False, index=idx, columns=cols)
    rb = list(ctx["rebal"]) + [idx[-1] + pd.Timedelta(days=1)]
    for a, b in zip(rb[:-1], rb[1:]):
        m = (idx > a) & (idx <= b)
        U.loc[m, list(uni[a])] = True          # 월말 a 에 정한 유니버스를 다음 달 동안 사용
    U = U.loc[idx > start]
    d = dict(name=name, C=C, R=R, U=U, rf=ctx["rf_d"].reindex(idx).fillna(0.0), bench=ctx["bench"].reindex(idx).fillna(0.0),
             idx=ctx["idx"].reindex(idx).ffill(), cost=ctx["cost"], bench_name=ctx["bench_name"],
             lim=ctx.get("lim"), nbad=ctx.get("nbad"), n_breaks=len(ctx["breaks"]) if "breaks" in ctx else None)
    pd.to_pickle(d, fn)
    return d


def features(mk, n=20, slow=200, cf_source=None):
    """z(볼린저 위치), 200일선 위 여부. cf_source 가 있으면 그 가격(잡음 제거 가격 등)으로 계산"""
    CF = mk["C"].ffill() if cf_source is None else cf_source
    ma = CF.rolling(n, min_periods=n).mean()
    sd = CF.rolling(n, min_periods=n).std()
    z = (CF - ma) / sd
    ma_s = CF.rolling(slow, min_periods=slow).mean()
    up = CF > ma_s
    return z.astype("float32"), up


# ---------------------------------------------------------------- 이벤트 백테스트
def run(mk, z, up, k=2.0, exit_z=0.0, H=10, K=20, cost=None, use_trend=True, regime=False,
        stop_trend=False, start=None, end=None, random_seed=None, ignore_z=False, rsi=None, rsi_max=None):
    """반환 dict(ret, gross, n_hold, trades(DataFrame), turn)"""
    cost = mk["cost"] if cost is None else cost
    U = mk["U"]
    dates = U.index
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    cols = U.columns
    Zv = z.reindex(index=dates, columns=cols).values
    UPv = up.reindex(index=dates, columns=cols).fillna(False).values
    Uv = U.reindex(index=dates).values
    Cv = mk["C"].reindex(index=dates, columns=cols).values
    Rv = mk["R"].reindex(index=dates, columns=cols).fillna(0.0).values
    rfv = mk["rf"].reindex(dates).fillna(0.0).values
    tradable = ~np.isnan(Cv)
    ent = Uv & tradable if ignore_z else Uv & (Zv < -k) & tradable
    if use_trend:
        ent &= UPv
    if rsi is not None:
        ent &= (rsi.reindex(index=dates, columns=cols).values < rsi_max)
    if regime:
        ix = mk["idx"].reindex(dates)
        reg = (ix > ix.rolling(200, min_periods=200).mean()).values
    else:
        reg = np.ones(len(dates), bool)
    ext = (Zv >= exit_z)
    rng = np.random.default_rng(random_seed) if random_seed is not None else None
    T = len(dates)
    ret = np.zeros(T)
    gross = np.zeros(T)
    nh = np.zeros(T, int)
    held = {}            # col -> [entry_index, 누적수익]
    trades = []
    pending_cost = 0.0
    for t in range(1, T):
        # 1) 오늘(t) 수익: 어제 종가 기준 보유분
        if held:
            ids = np.fromiter(held.keys(), int)
            rr = Rv[t, ids]
            g = rr.sum() / K + (1 - len(ids) / K) * rfv[t]
            for j, x in zip(ids, rr):
                held[j][1] = (1 + held[j][1]) * (1 + x) - 1
        else:
            g = rfv[t]
        gross[t] = g
        ret[t] = (1 + g) * (1 - pending_cost) - 1
        nh[t] = len(held)
        pending_cost = 0.0
        # 2) 오늘 종가에 매매 (신호는 어제 t-1 종가 기준)
        nchg = 0
        for j in list(held.keys()):
            e0, cr = held[j]
            age = t - e0
            out = ext[t - 1, j] or age >= H
            if stop_trend and not UPv[t - 1, j]:
                out = True
            if out and tradable[t, j]:
                trades.append((dates[e0], dates[t], cols[j], age, cr))
                del held[j]
                nchg += 1
            elif out and age >= H + 20:              # 거래정지·상장폐지로 20일 넘게 못 판 자리는 정리(수익은 이미 반영)
                trades.append((dates[e0], dates[t], cols[j], age, cr))
                del held[j]
        free = K - len(held)
        if free > 0 and reg[t - 1]:
            cand = np.where(ent[t - 1] & tradable[t])[0]
            cand = np.array([c for c in cand if c not in held], int)
            if len(cand):
                if rng is not None:
                    pick = rng.permutation(cand)[:free]
                else:
                    pick = cand[np.argsort(Zv[t - 1, cand])][:free]
                for j in pick:
                    held[int(j)] = [t, 0.0]
                    nchg += 1
        pending_cost = nchg / K * cost
    tr = pd.DataFrame(trades, columns=["진입일", "청산일", "종목", "보유일", "수익"])
    idx = pd.DatetimeIndex(dates)
    return dict(ret=pd.Series(ret, idx).iloc[1:], gross=pd.Series(gross, idx).iloc[1:], n_hold=pd.Series(nh, idx).iloc[1:],
                trades=tr)


def random_entries(mk, z, up, n_seed=5, **kw):
    """같은 규칙에서 진입 종목만 무작위(후보 = 유니버스·200일선 위 전체). 비교 대조군"""
    outs = [run(mk, z, up, random_seed=s, ignore_z=True, **kw)["ret"] for s in range(n_seed)]
    return pd.concat(outs, axis=1).mean(axis=1)


def summarize(mk, res, name):
    m = E.metrics(res["ret"], mk["rf"], bench=mk["bench"], name=name)
    tr = res["trades"]
    yrs = len(res["ret"]) / 252
    m["거래 수"] = len(tr)
    m["연 거래 수"] = len(tr) / yrs
    m["승률"] = float((tr["수익"] > 0).mean()) if len(tr) else np.nan
    m["건당 평균(비용 전)"] = float(tr["수익"].mean()) if len(tr) else np.nan
    m["평균 보유일"] = float(tr["보유일"].mean()) if len(tr) else np.nan
    m["평균 보유 종목"] = float(res["n_hold"].mean())
    return m


# ---------------------------------------------------------------- 횡단면(BRAIN 형태) 검사
def xs_test(mk, z, up, cond=True, nq=10, delay=1, start=None):
    """매일 유니버스(+200일선 위) 안에서 알파 = −z 순위. delay=1: t 신호 → t+1 종가 진입 → t+2 수익.
    반환: 일별 상위−하위 분위 수익(비용 전), 순위 IC, 상위·하위 종목 회전율"""
    U = mk["U"]
    a = (-z).reindex_like(U)
    m = U & a.notna()
    if cond:
        m &= up.reindex_like(U).fillna(False)
    a = a.where(m)
    fwd = mk["R"].reindex_like(U).shift(-(delay + 1))
    if start is not None:
        a = a.loc[a.index >= pd.Timestamp(start)]
        fwd = fwd.loc[a.index]
    rk = a.rank(axis=1, pct=True)
    cnt = a.notna().sum(axis=1)
    top = rk > 1 - 1 / nq
    bot = rk <= 1 / nq
    f = fwd.where(a.notna())
    sp = f.where(top).mean(axis=1) - f.where(bot).mean(axis=1)
    ic = rk.corrwith(f.rank(axis=1, pct=True), axis=1)
    ok = cnt >= nq * 5
    tt = top.astype(float)
    turn = (tt.diff().abs().sum(axis=1) / tt.sum(axis=1).replace(0, np.nan) / 2)
    return sp[ok].dropna(), ic[ok].dropna(), turn[ok].mean()


def xs_stats(sp, ic, cost_bps=0.0, turn=0.0):
    sp_n = sp - 2 * turn * cost_bps / 1e4      # 롱숏 두 다리 × 회전율 × 편도 비용
    yrs = len(sp) / 252
    return {"일평균 롱숏(bp)": sp.mean() * 1e4, "연율 롱숏": sp.mean() * 252, "롱숏 샤프": sp.mean() / sp.std() * np.sqrt(252),
            "t값": sp.mean() / sp.std() * np.sqrt(len(sp)), "평균 IC": ic.mean(), "IC t": ic.mean() / ic.std() * np.sqrt(len(ic)),
            "상위 분위 일 회전율": turn, f"비용 {cost_bps:.0f}bp 뒤 연율": sp_n.mean() * 252,
            f"비용 {cost_bps:.0f}bp 뒤 샤프": sp_n.mean() / sp_n.std() * np.sqrt(252), "일수": len(sp), "연수": round(yrs, 1)}


def data_check(mk, res):
    """가격제한폭 초과 건수(국내), 포트폴리오 극단일"""
    out = {}
    R = mk["R"]
    if mk["name"] == "KR":
        lim = pd.Series(np.where(R.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=R.index)
        over = (R.abs().gt(lim + 0.005, axis=0)) & mk["U"].reindex_like(R).fillna(False)
        out["가격제한폭 초과(유니버스 안)"] = int(over.sum().sum())
    r = res["ret"]
    out["극단 상위 5일"] = ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nlargest(5).items())
    out["극단 하위 5일"] = ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nsmallest(5).items())
    out["변동성/지수"] = r.std() / mk["bench"].reindex(r.index).std()
    return out
