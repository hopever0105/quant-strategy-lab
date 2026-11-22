# -*- coding: utf-8 -*-
"""일목균형표 계산과 전략 신호

모든 신호는 그 봉(주봉이면 금요일) 종가까지 아는 값만 쓴다. 포지션은 다음 봉 수익에 적용(backtest.py).
- 전환선 = (최근 9봉 최고 + 최저) / 2
- 기준선 = (최근 26봉 최고 + 최저) / 2
- 선행스팬1(지금 계산) = (전환선 + 기준선) / 2, 선행스팬2(지금 계산) = (최근 52봉 최고 + 최저) / 2
- 오늘 보이는 구름 = 26봉 전에 계산한 선행스팬1·2 (shift(26)) → 미래정보 아님
- 후행스팬 조건 = 오늘 종가 > 26봉 전 종가
"""
import numpy as np
import pandas as pd


def to_weekly(x):
    """일봉 OHLCV → 주봉(금요일 마감). 그 주 거래일이 없으면 빠짐."""
    w = x.resample("W-FRI").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"})
    w = w.dropna(subset=["c"])
    return w


def mid(h, l, n):
    return (h.rolling(n, min_periods=n).max() + l.rolling(n, min_periods=n).min()) / 2


def vwmid(c, v, n):
    """거래량 가중 평균가 (거래량 없으면 NaN)"""
    vv = v.where(v > 0)
    return (c * vv).rolling(n, min_periods=n).sum() / vv.rolling(n, min_periods=n).sum()


def ichimoku(b, p=(9, 26, 52), how="mid"):
    t, k, s = p
    h, l, c = b["h"], b["l"], b["c"]
    if how == "vw":
        ten, kij, sb = vwmid(c, b["v"], t), vwmid(c, b["v"], k), vwmid(c, b["v"], s)
    else:
        ten, kij, sb = mid(h, l, t), mid(h, l, k), mid(h, l, s)
    sa_now = (ten + kij) / 2
    sa, sbb = sa_now.shift(k), sb.shift(k)
    top, bot = np.maximum(sa, sbb), np.minimum(sa, sbb)
    top = top.where(sa.notna() & sbb.notna())
    bot = bot.where(sa.notna() & sbb.notna())
    return pd.DataFrame({"c": c, "ten": ten, "kij": kij, "sa_now": sa_now, "sb_now": sb, "top": top, "bot": bot,
                         "chik": c > c.shift(k), "c_lag": c.shift(k)})


def hysteresis(on, off, index):
    """on 이면 1, off 이면 0, 둘 다 아니면 직전 값 유지. 처음은 0."""
    s = pd.Series(np.nan, index=index)
    s[on.fillna(False)] = 1.0
    s[off.fillna(False) & ~on.fillna(False)] = 0.0
    return s.ffill().fillna(0.0)


def zscore(x, n=104):
    m = x.rolling(n, min_periods=n // 2).mean()
    sd = x.rolling(n, min_periods=n // 2).std()
    return (x - m) / sd


def obv(b):
    r = b["c"].diff()
    v = b["v"].where(b["v"] > 0)
    return (np.sign(r) * v).fillna(0).cumsum().where(v.notna().cumsum() > 0)


# ---------------------------------------------------------------- 전략
def strategies(b, mac, cur, p=(9, 26, 52)):
    """b: 봉 OHLCV, mac: 같은 날짜축 거시(VIX10, T10Y3M, BAA10Y, NFCI, SAHM, DXY, FX), cur: 통화.
    반환: {전략 코드: (이름, 포지션 Series 0~1, 분류)}"""
    I = ichimoku(b, p)
    c, ten, kij, top, bot = I["c"], I["ten"], I["kij"], I["top"], I["bot"]
    ready = top.notna() & kij.notna()
    idx = b.index
    out = {}

    def add(code, name, pos, grp):
        pos = pos.astype(float).where(ready, 0.0)
        out[code] = (name, pos.clip(0, 1), grp)

    above, below = c > top, c < bot
    s01 = hysteresis(above, below, idx)
    add("S01", "구름 위 보유(구름 안은 직전 유지)", s01, "A 가격 vs 일목")
    add("S02", "구름 위만 보유(구름 안은 현금)", above, "A 가격 vs 일목")
    add("S03", "기준선 위 보유", c > kij, "A 가격 vs 일목")
    add("S04", "전환선 > 기준선", ten > kij, "A 가격 vs 일목")
    add("S05", "후행스팬 위(26봉 전 종가보다 높음)", I["chik"], "A 가격 vs 일목")
    add("S06", "앞 구름 양운(선행1 > 선행2)", I["sa_now"] > I["sb_now"], "A 가격 vs 일목")
    bull3 = above & (ten > kij) & I["chik"]
    bear3 = below & (ten < kij) & ~I["chik"]
    add("S07", "삼역호전 진입·삼역역전 청산", hysteresis(bull3, bear3, idx), "A 가격 vs 일목")
    score = (above.astype(float) + (c > kij) + (ten > kij) + I["chik"] + (I["sa_now"] > I["sb_now"])) / 5
    add("S08", "일목 점수 비중(5조건 평균)", score, "A 가격 vs 일목")

    # B 차이의 크기
    thick = (top - bot).replace(0, np.nan)
    add("S09", "구름 안 위치만큼 비중", ((c - bot) / thick).clip(0, 1).fillna(above.astype(float)), "B 차이 크기")
    gap = c / kij - 1
    gz = zscore(gap)
    add("S10", "구름 위 + 기준선 이격 과열(z>2)이면 절반", s01 * np.where(gz > 2, 0.5, 1.0), "B 차이 크기")
    dip_on = (c > bot) & (I["sa_now"] > I["sb_now"]) & (c <= kij)
    add("S11", "양운에서 기준선 눌림 매수, 구름 아래 청산", hysteresis(dip_on, below, idx), "B 차이 크기")
    add("S12", "이격 역추세: z<-1.5 매수, 이격>0 청산", hysteresis(gz < -1.5, gap > 0, idx), "B 차이 크기")
    add("S13", "이격 역추세 + 앞 구름 양운일 때만", hysteresis((gz < -1.5) & (I["sa_now"] > I["sb_now"]), (gap > 0) | below, idx), "B 차이 크기")

    # C 거래량
    v = b["v"].where(b["v"] > 0)
    vr = v / v.rolling(52, min_periods=26).mean()
    brk = above & ~above.shift(1, fill_value=False)
    add("S14", "구름 돌파 주 거래량 1.5배 이상일 때만 진입", hysteresis(brk & (vr > 1.5), below, idx), "C 거래량")
    ob = obv(b)
    ob_b = pd.DataFrame({"h": ob, "l": ob, "c": ob, "v": b["v"]}, index=idx)
    OI = ichimoku(ob_b, p)
    obs = hysteresis(ob > OI["top"], ob < OI["bot"], idx)
    add("S15", "OBV 구름 위", obs, "C 거래량")
    add("S16", "가격 구름 위 + OBV 구름 위", s01 * obs, "C 거래량")
    VI = ichimoku(b, p, how="vw")
    add("S17", "거래량 가중 일목 구름 위", hysteresis(c > VI["top"], c < VI["bot"], idx), "C 거래량")
    add("S18", "구름 위 + 거래량 52봉 평균 이상(아니면 절반)", s01 * np.where(vr >= 1.0, 1.0, 0.5), "C 거래량")

    # D 거시 필터 (S01 위에 얹음)
    add("S19", "구름 위 + VIX 10일 평균 25 미만", s01 * ~(mac["VIX10"] >= 25), "D 거시 필터")
    add("S20", "구름 위 + 장단기 금리 역전 아님", s01 * ~(mac["T10Y3M"] < 0), "D 거시 필터")
    add("S21", "구름 위 + BAA 스프레드 13주 +0.5%p 미만", s01 * ~(mac["BAA_chg"] > 0.5), "D 거시 필터")
    add("S22", "구름 위 + 금융여건지수(NFCI) 0 이하", s01 * ~(mac["NFCI"] > 0), "D 거시 필터")
    add("S23", "구름 위 + 삼의 법칙 0.5 미만", s01 * ~(mac["SAHM"] >= 0.5), "D 거시 필터")
    add("S24", "구름 위 + 달러인덱스 52주선 아래", s01 * ~(mac["DXY_gap"] > 0), "D 거시 필터")
    if cur != "USD":
        add("S25", "구름 위 + 그 나라 통화 52주선 위(강세)", s01 * ~(mac["FX_gap"] < 0), "D 거시 필터")
    bad = ((mac["VIX10"] >= 25).astype(int) + (mac["T10Y3M"] < 0) + (mac["BAA_chg"] > 0.5) + (mac["NFCI"] > 0)
           + (mac["SAHM"] >= 0.5))
    add("S26", "구름 위 + 거시 경고 2개 이상이면 현금", s01 * (bad < 2), "D 거시 필터")
    add("S27", "구름 위 비중 × (1 − 거시 경고 수/5)", s01 * (1 - bad / 5), "D 거시 필터")

    # Z 비교용 (일목 아님): 일목이 단순 이동평균·모멘텀을 넘는지 보기 위한 기준
    wk = 1 if len(idx) < 2 or (idx[1] - idx[0]).days >= 5 else 5  # 주봉이면 1, 일봉이면 5 (주 → 거래일)
    add("Z1", "비교: 40주(200일) 이동평균 위", c > c.rolling(40 * wk).mean(), "Z 비교(일목 아님)")
    add("Z2", "비교: 12개월 수익 > 0", c > c.shift(52 * wk), "Z 비교(일목 아님)")
    add("Z3", "비교: 26주 이동평균 위", c > c.rolling(26 * wk).mean(), "Z 비교(일목 아님)")
    return out, I


def macro_frame(d, idx, cur, freq):
    """거시 지표를 봉 날짜축으로 (그 봉 종가 시점에 알려진 마지막 값)"""
    m = d["macro"].copy()
    m["VIX10"] = m["VIX"].rolling(10, min_periods=5).mean()
    m["BAA_chg"] = m["BAA10Y"] - m["BAA10Y"].shift(63)
    m["DXY_gap"] = m["DXY"] / m["DXY"].rolling(250, min_periods=200).mean() - 1
    fx = d["fx_usd"][cur].shift(1)
    m["FX_gap"] = fx / fx.rolling(250, min_periods=200).mean() - 1
    m = m[["VIX10", "T10Y3M", "BAA_chg", "NFCI", "SAHM", "DXY_gap", "FX_gap"]]
    return m.reindex(m.index.union(idx)).ffill().reindex(idx)
