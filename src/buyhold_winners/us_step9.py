# -*- coding: utf-8 -*-
"""9단계: 미국판 — 한국에서 나온 '오래 들고 있기 좋은 종목' 특징을 미국에서 다시 시험하고 BRAIN 수식으로 옮김

데이터 (MySQL stock_db, KRX 아님)
- us_price: 수정종가·종가·거래량 (ETF 제외: us_ticker.ETF='N'). 1997~
- us_fs: 발행주식수(EntityCommonStockSharesOutstanding, 없으면 CommonStockSharesOutstanding), '제출일' 이후에만 사용 → 2009~
유니버스: 매월 말, 주가 ≥ $5, 60일 평균 거래대금 상위 1,000종목 (대형·중형)
주의: us_price는 지금 살아 있는 종목 위주라 상장폐지 종목이 빠져 있을 수 있음(생존편향) → 수익 수준보다 '상위−하위 차이'를 본다.
신호 (그달 말까지 데이터만)
  회전율   = 20일 평균 거래량 ÷ 발행주식수          (낮을수록 좋다고 가정)   BRAIN: rank(-ts_mean(volume,20)/sharesout)
  저변동   = 60일 일간 수익률 표준편차              (낮을수록)              BRAIN: rank(-ts_std_dev(returns,60))
  3년낙폭  = 직전 756일 최대낙폭 크기               (작을수록)              BRAIN: rank(ts_min(close/ts_max(close,756)-1,756))  ※ 근사: 756일 창 안 고점 대비 최저
  결합     = 세 순위 평균                                                    BRAIN: rank(rank(-ts_mean(volume,20)/sharesout)+rank(-ts_std_dev(returns,60))+rank(ts_min(close/ts_max(close,756)-1,756)))
평가: 매월 5분위 → 다음 1·12·36개월 보유 수익. 상위(좋은 쪽)−하위, 상위−전체 동일가중. Newey-West t(시차 = 보유 개월).
      순위 정보계수(IC), 앞뒤(2000~2012 / 2013~) 나눠서.
출력: results/9_미국_요약.csv, 9_미국_연도별.csv, 9_BRAIN_수식.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import data as D
from step4_traits import nw_t

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(D.QUANT / "backfill"))
from bf_common import connect  # noqa: E402

CACHE = D.WORK / "us_panel.pkl"
TOPN = 1000


def load_us():
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    con = connect()
    tk = pd.read_sql("SELECT DISTINCT 티커 FROM us_ticker WHERE ETF='N'", con)["티커"].tolist()
    parts = []
    q = ("SELECT p.날짜, p.티커, p.종가, p.수정종가, p.거래량 FROM us_price p "
         "WHERE p.날짜 >= '1997-01-01' AND p.티커 IN ({})")
    for i in range(0, len(tk), 400):
        ch = tk[i:i + 400]
        s = q.format(",".join(["%s"] * len(ch)))
        parts.append(pd.read_sql(s, con, params=ch))
        print("가격", i, len(tk), flush=True)
    L = pd.concat(parts, ignore_index=True)
    L["날짜"] = pd.to_datetime(L["날짜"])
    adj = L.pivot_table(index="날짜", columns="티커", values="수정종가").astype("float32")
    raw = L.pivot_table(index="날짜", columns="티커", values="종가").astype("float32")
    vol = L.pivot_table(index="날짜", columns="티커", values="거래량").astype("float32")
    sh = pd.read_sql("SELECT 티커, 태그, 종료, 값, 제출일 FROM us_fs WHERE 태그 IN "
                     "('EntityCommonStockSharesOutstanding','CommonStockSharesOutstanding')", con)
    sh["제출일"] = pd.to_datetime(sh["제출일"])
    sh = sh[sh["값"] > 0]
    sh["우선"] = (sh["태그"] == "EntityCommonStockSharesOutstanding").astype(int)
    sh = sh.sort_values(["티커", "제출일", "우선"]).drop_duplicates(["티커", "제출일"], keep="last")
    out = dict(adj=adj, raw=raw, vol=vol, sh=sh[["티커", "제출일", "값"]])
    pd.to_pickle(out, CACHE)
    return out


def shares_asof(sh, dates, cols):
    """제출일 기준으로 그날까지 공시된 마지막 발행주식수 (날짜×티커, 월말만)"""
    S = sh.pivot_table(index="제출일", columns="티커", values="값", aggfunc="last")
    S = S.reindex(columns=cols)
    S = S.reindex(S.index.union(dates)).ffill(limit=None).reindex(dates)
    return S


def main():
    d = load_us()
    adj, raw, vol = d["adj"], d["raw"], d["vol"]
    adj = adj.where(adj > 0)
    r = adj.pct_change(fill_method=None)
    # 하루 ±80% 넘는 값은 데이터 오류로 보고 결측 처리 (미국은 가격제한 없음 → 느슨한 기준)
    r = r.where(r.abs() < 0.8)
    dates = adj.index
    me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).last().values
    me = pd.DatetimeIndex(me)
    me = me[(me >= "2000-01-01")]
    dv = (raw * vol).rolling(60, min_periods=40).mean()
    vol60 = r.rolling(60, min_periods=40).std()
    v20 = vol.rolling(20, min_periods=15).mean()
    lp = np.log(adj.ffill())
    roll_max = adj.ffill().rolling(756, min_periods=500).max()
    dd = adj.ffill() / roll_max - 1
    mdd3 = dd.rolling(756, min_periods=500).min()
    SH = shares_asof(d["sh"], me, adj.columns)
    px_me = adj.ffill().reindex(me)
    rows = []
    for i, t in enumerate(me):
        if i + 1 >= len(me):
            break
        ok = (raw.loc[t] >= 5) & dv.loc[t].notna()
        U = dv.loc[t][ok].nlargest(TOPN).index
        f = pd.DataFrame(index=U)
        f["회전율"] = -(v20.loc[t, U] / SH.loc[t, U])
        f["저변동"] = -vol60.loc[t, U]
        f["3년낙폭"] = mdd3.loc[t, U]
        R = f.rank(pct=True)
        f["결합"] = R.mean(axis=1, skipna=False).where(R.notna().sum(axis=1) == 3)
        f["결합(회전율 없이)"] = R[["저변동", "3년낙폭"]].mean(axis=1)
        p0 = px_me.loc[t, U]
        for k in [1, 12, 36]:
            if i + k < len(me):
                f[f"fwd{k}"] = px_me.iloc[i + k][U] / p0 - 1     # 그 사이 사라진 종목은 NaN(생존편향 쪽)
        f["월"] = t
        rows.append(f.reset_index().rename(columns={"index": "티커"}))
    X = pd.concat(rows, ignore_index=True)
    X.to_pickle(D.WORK / "us_signals.pkl")
    sig = ["회전율", "저변동", "3년낙폭", "결합", "결합(회전율 없이)"]
    out, yr_rows = [], []
    for s in sig:
        for k in [1, 12, 36]:
            col = f"fwd{k}"
            m = X.dropna(subset=[s, col]).copy()
            if m.empty:
                continue
            m["q"] = m.groupby("월")[s].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False) + 1)
            g = m.groupby(["월", "q"])[col].mean().unstack()
            allm = m.groupby("월")[col].mean()
            ann = 12.0 / k
            spread = (g[5] - g[1]) * ann        # 연율화(단순)
            top_ex = (g[5] - allm) * ann
            ic = m.groupby("월").apply(lambda x: x[s].corr(x[col], method="spearman"))
            for nm, ser in [("전체", None), ("2000~2012", "2012-12-31"), ("2013~", "2013-01-01")]:
                if ser is None:
                    sel = spread.index
                elif nm == "2000~2012":
                    sel = spread.index[spread.index <= ser]
                else:
                    sel = spread.index[spread.index >= ser]
                if len(sel) < 12:
                    continue
                out.append({"신호": s, "보유개월": k, "구간": nm, "시작": sel.min().date(), "개월수": len(sel),
                            "상위−하위 연%": spread[sel].mean() * 100, "t(NW)": nw_t(spread[sel].values, k),
                            "상위−전체 연%": top_ex[sel].mean() * 100, "상위−전체 t": nw_t(top_ex[sel].values, k),
                            "IC": ic[sel].mean(), "IC t": nw_t(ic[sel].values, k),
                            "상위 이긴 달 비율%": (top_ex[sel] > 0).mean() * 100})
            if k == 12:
                y = spread.groupby(spread.index.year).mean()
                for yy, v in y.items():
                    yr_rows.append({"신호": s, "연도": yy, "상위−하위(12개월, 연%)": v * 100})
        print(s, "완료", flush=True)
    O = pd.DataFrame(out)
    O.round(3).to_csv(D.OUT / "9_미국_요약.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yr_rows).round(2).to_csv(D.OUT / "9_미국_연도별.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 200)
    print(O.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
