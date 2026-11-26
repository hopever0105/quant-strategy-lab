# -*- coding: utf-8 -*-
"""시장별 공통 준비물 (한국·미국). 각 단계 스크립트가 같은 입력을 쓰도록 한곳에서 만든다."""
import numpy as np
import pandas as pd

import data as D
import engine as E

KR_START = "2000-01-01"
US_START = "2000-01-01"
COST_KR = 0.0025    # 편도 0.25% (매도 거래세·수수료·슬리피지 포함 가정) → 왕복 0.5%
COST_US = 0.0010    # 편도 0.10% → 왕복 0.2%
TOP_KR = 500        # 월말 시가총액 상위 500 (60일 평균 거래대금 1억 원 이상)
#   ※ 처음엔 거래대금 상위 500 으로 했으나 '최근 거래가 몰린 종목' 효과로 동일가중이 연 −6%(코스피 +7%) → 시가총액 기준으로 바꿈.
#     거래대금 기준 결과는 results/1b_거래대금유니버스.csv 에 남김
TOP_US = 1000       # 60일 평균 거래대금 상위 1,000 (주가 $5 이상)


def kr_ctx():
    d = D.load_kr()
    c, r, amt = d["c"], d["r"], d["amt"]
    names = d["names"]
    pref = [x for x in c.columns if not str(x).endswith("0")]               # 우선주
    spac = names[names.fillna("").str.contains("스팩")].index.tolist()      # 스팩(이름 아는 것만)
    exclude = set(pref) | set(spac)
    me = D.month_ends(c.index, KR_START)
    rebal, end = list(me[:-1]), c.index[-1]                                 # 마지막 달(10-22까지)은 끝점으로만
    rf_d = D.load_rf_kr(c.index)
    k = D.load_kospi().reindex(c.index).ffill()
    bench = k.pct_change().fillna(0.0)
    mkt12 = k / k.shift(252) - 1
    mcap = D.load_mcap_kr(rebal)
    return dict(name="한국", c=c, cf=c.ffill(), r=r, amt=amt, rf_d=rf_d, rebal=rebal, end=end, bench=bench,
                bench_name="코스피", idx=k, mkt12=mkt12, exclude=exclude, extra=None, cost=COST_KR, top=TOP_KR,
                size=mcap, min_adv=1e8, breaks=d["breaks"], lim=d["lim"], n_pref=len(pref), n_spac=len(spac))


def us_ctx():
    u = D.load_us()
    adj, raw, vol, r = u["adj"], u["raw"], u["vol"], u["r"]
    dv = (raw * vol).fillna(0.0)
    extra = raw.ffill() >= 5
    me = D.month_ends(adj.index, US_START)
    rebal, end = list(me[:-1]), adj.index[-1]
    rf_d = D.load_rf_us(adj.index)
    spy = D.load_spy().reindex(adj.index).ffill()
    bench = spy.pct_change().fillna(0.0)
    mkt12 = spy / spy.shift(252) - 1
    return dict(name="미국", c=adj, cf=adj.ffill(), r=r, amt=dv, rf_d=rf_d, rebal=rebal, end=end, bench=bench,
                bench_name="SPY", idx=spy, mkt12=mkt12, exclude=None, extra=extra, cost=COST_US, top=TOP_US,
                nbad=u["nbad"])


def prep(ctx, top=None, lookback=252, skip=21):
    """유니버스·모멘텀·절대 기준·시장 필터·다음 달 수익"""
    top = ctx["top"] if top is None else top
    uni = E.universe(ctx["c"], ctx["amt"], ctx["rebal"], top, lookback=lookback,
                     exclude=ctx["exclude"], extra=ctx["extra"], size=ctx.get("size"), min_adv=ctx.get("min_adv", 0.0))
    mom = E.momentum(ctx["cf"], lookback, skip)
    rf_stk = E.rf_cum(ctx["rf_d"], lookback, skip)
    rf_mkt = E.rf_cum(ctx["rf_d"], 252, 0)
    mkt_on = (ctx["mkt12"] > rf_mkt).reindex(ctx["rebal"]).fillna(True)
    pts = list(ctx["rebal"]) + [ctx["end"]]
    P = ctx["cf"].loc[pts]
    fwd = (P.shift(-1) / P - 1).iloc[:-1]
    return dict(uni=uni, mom=mom, rf_stk=rf_stk, mkt_on=mkt_on, fwd=fwd)


def ew_weights(uni):
    return {t: pd.Series(1.0 / len(u), index=u) for t, u in uni.items() if len(u)}


def four_variants(ctx, pp, q=0.1, score=None):
    """A 상대만 / B 듀얼(종목 절대) / C 듀얼(시장 절대) / D 듀얼(둘 다)"""
    s = pp["mom"] if score is None else score
    m = pp["mom"]
    return {
        "A 상대 모멘텀": E.select(s, pp["uni"], q),
        "B 듀얼(종목 절대)": E.select(s, pp["uni"], q, abs_thr=pp["rf_stk"], abs_val=m),
        "C 듀얼(시장 절대)": E.select(s, pp["uni"], q, mkt_on=pp["mkt_on"]),
        "D 듀얼(종목+시장)": E.select(s, pp["uni"], q, abs_thr=pp["rf_stk"], abs_val=m, mkt_on=pp["mkt_on"]),
    }
