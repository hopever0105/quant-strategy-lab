# -*- coding: utf-8 -*-
"""3단계(보완 2회차): 1회차에서 나온 약점을 고치는 점수들 비교

1회차 결과에서 나온 질문
 - 한국: 10분위가 뒤집힌 U자(6~9분위는 동일가중보다 좋고 맨 위 10분위·맨 아래가 나쁨) → 맨 위 '과열' 종목을 거르는 점수면 나아지나?
 - 미국: 약세장 뒤 반등하는 달에 상위−하위가 월 −11%(t −3.9) → 시장 영향을 뺀 점수면 크래시가 줄어드나?
비교하는 점수 (모두 리밸런싱일 종가까지 아는 값만, 문헌에 있는 방식이라 결과 보고 만든 것 아님)
 S0 원래 12-1 모멘텀
 S1 변동성 조절 모멘텀  = 12-1 수익 ÷ 최근 252일 일간 변동성
 S2 잔차 모멘텀        = 최근 36개월 월수익을 시장에 회귀한 잔차의 (t-11~t-1개월 합) ÷ 잔차 표준편차 (Blitz·Huij·Martens 2011)
 S3 52주 고점 근접     = 종가 ÷ 최근 252일 최고 종가 (George·Hwang 2004)
 S4 12-1 + 장부 제외    = 60일 변동성 상위 20% 를 먼저 빼고 12-1 순위 (신호 장부 2번 '변동성 높으면 나쁨')
판정: 앞 절반(2000~2012)에서 고르고 뒤 절반(2013~)에서 확인. 고르는 기준 = 듀얼(D) 상위 20% 의 동일가중 대비 알파 t
출력: results/3_점수비교_<시장>.csv, 3_점수_10분위_<시장>.csv, 3_점수_크래시_<시장>.csv
"""
import sys

import numpy as np
import pandas as pd

import data as D
import engine as E
import setup as S

sys.stdout.reconfigure(encoding="utf-8")
SPLIT = pd.Timestamp("2013-01-01")


def resid_mom(ctx, rebal, win=36, form=(11, 1)):
    """월말 기준 잔차 모멘텀 (날짜×종목). 시장 = 벤치마크 지수"""
    pts = pd.DatetimeIndex(rebal)
    cf = ctx["cf"]
    me_all = D.month_ends(cf.index, "1990-01-01")
    P = cf.loc[me_all]
    M = (P / P.shift(1) - 1)
    M = M.where(cf.loc[me_all].notna() & cf.shift(1).loc[me_all].notna() | True)
    I = ctx["idx"].reindex(me_all)
    mk = (I / I.shift(1) - 1)
    out = {}
    pos = {d: i for i, d in enumerate(me_all)}
    alive = ctx["c"].loc[me_all].notna()
    for t in pts:
        i = pos[t]
        if i < win:
            continue
        R = M.iloc[i - win + 1:i + 1]
        A = alive.iloc[i - win:i + 1].values
        ok = A[:-1] & A[1:]                         # 그달 시작·끝에 거래된 달만
        R = R.where(ok)
        m = mk.iloc[i - win + 1:i + 1].values[:, None]
        n = R.notna().sum()
        mm = np.where(R.notna(), m, np.nan)
        mbar = np.nanmean(mm, axis=0)
        rbar = R.mean().values
        cov = np.nanmean((mm - mbar) * (R.values - rbar), axis=0)
        var = np.nanmean((mm - mbar) ** 2, axis=0)
        b = cov / np.where(var > 0, var, np.nan)
        a = rbar - b * mbar
        e = R.values - a - b * mm
        sd = np.nanstd(e, axis=0, ddof=1)
        lo, hi = form                                 # t-11 ~ t-1 개월
        es = np.nansum(e[win - lo - 1:win - hi], axis=0)
        cnt = np.sum(~np.isnan(e[win - lo - 1:win - hi]), axis=0)
        s = es / sd
        s[(n.values < 24) | (cnt < 9)] = np.nan
        out[t] = pd.Series(s, index=R.columns)
    return pd.DataFrame(out).T.reindex(index=cf.index)


def scores(ctx, pp):
    cf = ctx["cf"]
    r = ctx["r"]
    vol252 = r.rolling(252, min_periods=200).std()
    vol60 = r.rolling(60, min_periods=40).std()
    S0 = pp["mom"]
    S1 = S0 / vol252
    S2 = resid_mom(ctx, ctx["rebal"])
    S3 = cf / cf.rolling(252, min_periods=200).max()
    # S4: 유니버스 안 60일 변동성 상위 20% 를 NaN 처리
    S4 = S0.copy()
    S4 = S4.loc[ctx["rebal"]]
    for t, u in pp["uni"].items():
        v = vol60.loc[t, u]
        bad = v[v >= v.quantile(0.8)].index
        S4.loc[t, bad] = np.nan
    S4 = S4.reindex(cf.index)
    return {"S0 12-1": S0, "S1 변동성조절": S1, "S2 잔차": S2, "S3 52주고점": S3, "S4 12-1+고변동제외": S4}


def run(ctx, tag):
    pp = S.prep(ctx)
    ew = E.backtest(ctx["r"], ctx["rf_d"], S.ew_weights(pp["uni"]), cost=ctx["cost"], end=ctx["end"])["ret"]
    SC = scores(ctx, pp)
    rows, dec_rows, crash = [], [], []
    for sn, sc in SC.items():
        sc_r = sc.reindex(ctx["rebal"])
        # 팩터 (비용 전)
        sp, ic = E.spread_ic(sc_r, pp["fwd"], pp["uni"])
        for q in [0.1, 0.2, 0.3]:
            Ws = S.four_variants(ctx, pp, q=q, score=sc_r)
            for k in ["A 상대 모멘텀", "D 듀얼(종목+시장)"]:
                bt = E.backtest(ctx["r"], ctx["rf_d"], Ws[k], cost=ctx["cost"], end=ctx["end"])
                for lab, a, b in [("전체", None, None), ("앞(2000~2012)", None, SPLIT), ("뒤(2013~)", SPLIT, None)]:
                    def cut(s):
                        x = s
                        if a is not None:
                            x = x[x.index >= a]
                        if b is not None:
                            x = x[x.index < b]
                        return x
                    m = E.metrics(cut(bt["ret"]), ctx["rf_d"], ew, cut(bt["turn"]), name=k)
                    spx = cut(sp)
                    icx = cut(ic)
                    m.update(점수=sn, 상위비율=q, 구간=lab, 상위하위_월=spx.mean(), 상위하위_t=E.nw_t(spx)[1],
                             IC=icx.mean(), IC_t=E.nw_t(icx)[1])
                    rows.append(m)
        # 10분위
        d = []
        for t, u in pp["uni"].items():
            s = sc_r.loc[t, u]
            f = pp["fwd"].loc[t, u]
            mk = s.notna() & f.notna()
            if mk.sum() < 50:
                continue
            qq = pd.qcut(s[mk].rank(method="first"), 10, labels=False)
            g = f[mk].groupby(qq).mean() - f[mk].mean()
            g.name = t
            d.append(g)
        dd = pd.DataFrame(d)
        dec_rows.append(pd.Series({f"{i + 1}분위": dd[i].mean() * 12 for i in range(10)}, name=sn))
        # 크래시
        mk12 = ctx["mkt12"].reindex(sp.index)
        pts = list(ctx["rebal"]) + [ctx["end"]]
        I = ctx["idx"].loc[pts]
        mf = (I.shift(-1) / I - 1).iloc[:-1].reindex(sp.index)
        cond = (mk12 < 0) & (mf > 0.05)
        crash.append(dict(점수=sn, 반등달수=int(cond.sum()), 반등달_상위하위=sp[cond].mean(), t=E.nw_t(sp[cond])[1],
                          최악달=sp.min(), 최악달날짜=sp.idxmin().date()))
        print(tag, sn, flush=True)
    R = pd.DataFrame(rows).rename(columns={"알파(연)": "동일가중대비 알파(연)", "알파 t": "동일가중대비 알파 t"})
    R.to_csv(D.OUT / f"3_점수비교_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dec_rows).to_csv(D.OUT / f"3_점수_10분위_{tag}.csv", encoding="utf-8-sig")
    pd.DataFrame(crash).to_csv(D.OUT / f"3_점수_크래시_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle(SC, D.WORK / f"scores_{tag}.pkl")
    return R, pd.DataFrame(dec_rows), pd.DataFrame(crash)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for tag, fn in [("KR", S.kr_ctx), ("US", S.us_ctx)]:
        ctx = fn()
        R, dec, cr = run(ctx, tag)
        cols = ["점수", "전략", "상위비율", "구간", "연수익(CAGR)", "샤프", "최대낙폭", "동일가중대비 알파(연)", "동일가중대비 알파 t", "상위하위_t", "IC_t"]
        x = R[R["전략"].str.startswith("D")]
        print(x[cols].round(3).to_string())
        print(dec.round(3).to_string())
        print(cr.round(4).to_string())
