# -*- coding: utf-8 -*-
"""(F) 일목균형표 종목 단위: 코스피·코스닥 전 종목(상장폐지 포함), 주봉, 1999~2026

python stocks.py → results/stk_*.csv
- 국내 일봉은 quant/ohlc_panel.py load() 로만 읽음(단절 보정·급등 검사 포함)
- 거래량 대신 거래대금(amt) 사용. 가격 수준(수정주가)은 특징·필터에 쓰지 않음(미래정보)
- 유니버스: 그 주 종가가 있고, 직전 4주 평균 주간 거래대금 5억 원 이상
- 4주마다(겹치지 않게) 순위 → 다음 4주 수익. 상장폐지되면 마지막 가격까지의 수익(이후 현금 0)
- 질문: 일목 특징이 '200일선(40주선) 대비 위치'(이미 살아남은 신호, 장부 3번)를 넣고도 추가 설명력이 있는가
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT))
import ohlc_panel  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
H = 4
COST = 0.003  # 편도(수수료·세금·슬리피지)


def weekly(d):
    c = d["c"].resample("W-FRI").last()
    h = d["h"].resample("W-FRI").max()
    l = d["l"].resample("W-FRI").min()
    a = d["amt"].resample("W-FRI").sum(min_count=1)
    has = d["c"].notna().resample("W-FRI").sum() > 0
    c = c.where(has)
    # 시장 전체가 쉰 주(예: 2017-10 추석 연휴)는 행 자체를 뺀다. 빈 행이 남으면 52봉 rolling 이 그 뒤 78주 동안 NaN 이 됨
    live = c.notna().any(axis=1)
    return c[live], h.where(has)[live], l.where(has)[live], a.where(has)[live]


def features(c, h, l, a):
    def mid(n):
        return (h.rolling(n, min_periods=n).max() + l.rolling(n, min_periods=n).min()) / 2
    ten, kij, sb = mid(9), mid(26), mid(52)
    top = np.maximum((ten + kij).shift(26) / 2, sb.shift(26))
    bot = np.minimum((ten + kij).shift(26) / 2, sb.shift(26))
    ma40 = c.rolling(40, min_periods=40).mean()
    sign = np.sign(c.diff())
    obv = (sign * a).fillna(0).cumsum().where(c.notna())
    ob_top = np.maximum(((obv.rolling(9).max() + obv.rolling(9).min()) / 2 + (obv.rolling(26).max() + obv.rolling(26).min()) / 2).shift(26) / 2,
                        ((obv.rolling(52).max() + obv.rolling(52).min()) / 2).shift(26))
    F = {
        "40주선 이격(200일선 대비)": c / ma40 - 1,
        "기준선 이격": c / kij - 1,
        "구름 상단 이격": c / top - 1,
        "구름 하단 이격": c / bot - 1,
        "전환-기준": ten / kij - 1,
        "후행스팬(26주 수익)": c / c.shift(26) - 1,
        "삼역호전(0/1)": ((c > top) & (ten > kij) & (c > c.shift(26))).astype(float).where(top.notna()),
        "일목 점수(0~5)": ((c > top).astype(float) + (c > kij) + (ten > kij) + (c > c.shift(26))
                       + ((ten + kij) / 2 > sb)).where(top.notna()),
        "거래대금 비율(52주)": a / a.rolling(52, min_periods=26).mean(),
        "OBV 구름 위(0/1)": (obv > ob_top).astype(float).where(ob_top.notna()),
    }
    return F


def fm(Y, Xs, dates):
    """Fama-MacBeth: 날짜마다 순위(0~1) 회귀 → 계수 평균의 t (Newey-West 2)"""
    coefs = []
    for dt in dates:
        y = Y.loc[dt]
        X = pd.DataFrame({k: v.loc[dt] for k, v in Xs.items()})
        ok = y.notna() & X.notna().all(axis=1)
        if ok.sum() < 100:
            continue
        yy = y[ok] - y[ok].mean()
        XX = X[ok].rank(pct=True) - 0.5
        A = np.column_stack([np.ones(ok.sum()), XX.values])
        b = np.linalg.lstsq(A, yy.values, rcond=None)[0]
        coefs.append(pd.Series(b[1:], index=XX.columns, name=dt))
    C = pd.DataFrame(coefs)
    out = {}
    for k in C.columns:
        x = C[k].values
        n = len(x)
        m = x.mean()
        e = x - m
        s = (e @ e) / n
        for L in (1, 2):
            s += 2 * (1 - L / 3) * (e[L:] @ e[:-L]) / n
        out[k] = (m, m / np.sqrt(s / n))
    return out, C


def main():
    d = ohlc_panel.load(log=lambda *a, **k: None)
    c, h, l, a = weekly(d)
    F = features(c, h, l, a)
    cf = c.ffill()
    fwd = cf.shift(-H) / c - 1  # 상장폐지면 마지막 가격까지
    liq = (a.rolling(4, min_periods=4).mean() >= 5e8) & c.notna()
    dates = c.index[(c.index >= pd.Timestamp("2000-06-30"))][::H]
    dates = [x for x in dates if x <= fwd.dropna(how="all").index[-1]]
    Y = fwd.where(liq)
    Fu = {k: v.where(liq) for k, v in F.items()}

    # 1) 5분위 (상위 − 하위), 0/1 특징은 1 − 0
    rows = []
    for k, X in Fu.items():
        spr = []
        for dt in dates:
            x, y = X.loc[dt], Y.loc[dt]
            ok = x.notna() & y.notna()
            if ok.sum() < 100:
                continue
            x, y = x[ok], y[ok]
            if x.nunique() <= 6:
                hi, lo = y[x == x.max()].mean(), y[x == x.min()].mean()
            else:
                q = x.rank(pct=True)
                hi, lo = y[q > 0.8].mean(), y[q <= 0.2].mean()
            spr.append((dt, hi - lo))
        s = pd.Series(dict(spr))
        t = s.mean() / (s.std() / np.sqrt(len(s)))
        half = s.index < pd.Timestamp("2013-01-01")
        rows.append({"특징": k, "상위-하위 4주 평균": s.mean(), "t": t, "연환산": (1 + s.mean()) ** 13 - 1,
                     "플러스 비율": (s > 0).mean(), "2000~2012 평균": s[half].mean(), "2013~ 평균": s[~half].mean(),
                     "2013~ t": s[~half].mean() / (s[~half].std() / np.sqrt((~half).sum()))})
    q5 = pd.DataFrame(rows)
    q5.to_csv(OUT / "stk_quintile.csv", index=False, encoding="utf-8-sig")

    # 2) Fama-MacBeth: 40주선 이격 단독 / + 일목 특징 하나씩 / 전부
    base = "40주선 이격(200일선 대비)"
    fm_rows = []
    o, _ = fm(Y, {base: Fu[base]}, dates)
    fm_rows.append({"모형": "40주선 이격만", "특징": base, "계수(4주)": o[base][0], "t": o[base][1]})
    for k in Fu:
        if k == base:
            continue
        o1, _ = fm(Y, {k: Fu[k]}, dates)
        o2, _ = fm(Y, {base: Fu[base], k: Fu[k]}, dates)
        fm_rows.append({"모형": f"{k} 단독", "특징": k, "계수(4주)": o1[k][0], "t": o1[k][1]})
        fm_rows.append({"모형": f"40주선 + {k}", "특징": k, "계수(4주)": o2[k][0], "t": o2[k][1],
                        "40주선 t": o2[base][1]})
    allk = {k: v for k, v in Fu.items() if "(0/1)" not in k and "점수" not in k}
    o3, _ = fm(Y, allk, dates)
    for k, (m, t) in o3.items():
        fm_rows.append({"모형": "연속 특징 전부", "특징": k, "계수(4주)": m, "t": t})
    pd.DataFrame(fm_rows).to_csv(OUT / "stk_fm.csv", index=False, encoding="utf-8-sig")

    # 3) 포트폴리오: 삼역호전 종목 / 일목 점수 5 / 40주선 이격 상위 20% / 유니버스 동일가중 (4주 보유, 비용 편도 0.3%)
    def port(sel_fn, name):
        rets, prev = [], set()
        for dt in dates:
            y = Y.loc[dt]
            sel = sel_fn(dt) & y.notna()
            names = set(sel[sel].index)
            if not names:
                rets.append((dt, 0.0))
                prev = set()
                continue
            r = y[list(names)].mean()
            turn = len(names ^ prev) / max(len(names), 1) if prev else 1.0
            rets.append((dt, r - COST * min(turn, 2.0)))
            prev = names
        s = pd.Series(dict(rets))
        eq = (1 + s).cumprod()
        yrs = len(s) * H / 52
        return {"전략": name, "연수익률": eq.iloc[-1] ** (1 / yrs) - 1, "변동성": s.std() * np.sqrt(52 / H),
                "샤프(현금 0)": s.mean() / s.std() * np.sqrt(52 / H), "최대낙폭": (eq / eq.cummax() - 1).min(),
                "평균 종목 수": np.mean([((sel_fn(dt)) & Y.loc[dt].notna()).sum() for dt in dates[::13]])}, s

    U = lambda dt: Y.loc[dt].notna()
    P = [port(U, "유니버스 동일가중"),
         port(lambda dt: Fu["삼역호전(0/1)"].loc[dt] == 1, "삼역호전 종목"),
         port(lambda dt: Fu["일목 점수(0~5)"].loc[dt] == 5, "일목 점수 5"),
         port(lambda dt: Fu[base].loc[dt].rank(pct=True) > 0.8, "40주선 이격 상위 20%"),
         port(lambda dt: (Fu["삼역호전(0/1)"].loc[dt] == 1) & (Fu["거래대금 비율(52주)"].loc[dt] > 1.5), "삼역호전 + 거래대금 1.5배"),
         port(lambda dt: Fu[base].loc[dt].rank(pct=True) > 0.2, "40주선 이격 하위 20% 제외"),
         port(lambda dt: (Fu[base].loc[dt].rank(pct=True) > 0.2) & (Fu["일목 점수(0~5)"].loc[dt] >= 3), "하위 20% 제외 + 일목 점수 3 이상")]
    ps = pd.DataFrame([p[0] for p in P])
    ps.to_csv(OUT / "stk_portfolio.csv", index=False, encoding="utf-8-sig")
    R = pd.DataFrame({p[0]["전략"]: p[1] for p in P})
    R.to_csv(OUT / "stk_portfolio_returns.csv", encoding="utf-8-sig")
    # 데이터 검사: 포트폴리오 4주 수익 상·하위 5
    chk = []
    for col in R.columns:
        s = R[col]
        for dt, v in pd.concat([s.nlargest(5), s.nsmallest(5)]).items():
            chk.append({"전략": col, "날짜": dt.date(), "4주 수익": v})
    pd.DataFrame(chk).to_csv(OUT / "stk_check_extremes.csv", index=False, encoding="utf-8-sig")
    return q5, pd.DataFrame(fm_rows), ps


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    q5, f, ps = main()
    print(q5.round(4).to_string())
    print(f.round(4).to_string())
    print(ps.round(3).to_string())
