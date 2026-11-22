# -*- coding: utf-8 -*-
"""확장: 같은 규칙을 11개 지수에 + 원화 기준 + 여러 지표 섞기 + S&P500 1950~1989 표본 밖

python run_ext.py → results/x_*.csv
- 지수는 배당 제외 가격지수(나스닥100만 QQQ 배당 반영). 그 나라 3개월 금리로 현금·차입비용
- 원화 기준: 매달 50만 원을 그날 환율로 바꿔 사고, 끝날 때 원화로 평가
- 3단 감속의 VIX: 미국 지수는 VIX, 다른 나라는 (1) VIX 그대로 (2) 그 지수 20일 변동성을 VIX와 같은 백분위 기준으로 바꾼 값
"""
import numpy as np
import pandas as pd

import core as C
import data

D = data.load()
OUT = data.HERE / "results"
TICK = list(D["ichi"]["index"])
NAME = {t: D["ichi"]["index"][t][0] for t in TICK}


def frame(t):
    if t == "^NDX":
        return data.index_frame(D, t, "QQQ", data.DIV_BEFORE_QQQ)
    return data.index_frame(D, t)


def local_vix(f, vix_ref):
    """지수 20일 실현 변동성(×100)을 VIX와 같은 백분위 체계로: 그 지수 변동성의 순위를 VIX 분포의 같은 순위 값으로"""
    rv = f["r"].rolling(20).std() * np.sqrt(252) * 100
    pct = rv.expanding(252).rank(pct=True)
    q = np.nanquantile(vix_ref.dropna().values, np.clip(pct.fillna(0.5).values, 0, 1))
    return pd.Series(q, index=f.index).where(pct.notna())


def rules(f, vix_ref):
    c = f["c"]
    m200, m250 = C.sma(c, 200), C.sma(c, 250)
    ready = C.sma(c, 300).notna()
    dd = C.dd52(c)
    baa_up = (f["BAA10Y"] - f["BAA10Y"].shift(63)) > 0.5
    nfci = f["NFCI"] > 0
    vol20 = f["r"].rolling(20).std() * np.sqrt(252)
    b = {
        "200일선": c > m200, "250일선": c > m250, "50일선 > 200일선": C.sma(c, 50) > m200,
        "52주 고점 −15% 이내": dd > -0.15, "10개월선": C.month_end_ma(c) > 0,
        "섞기: 250일선 + 신용 스프레드 급등 아님": (c > m250) & ~baa_up,
        "섞기: 250일선 + 금융여건지수 0 이하": (c > m250) & ~nfci,
        "섞기: 50>200 그리고 52주 −15% 이내": (C.sma(c, 50) > m200) & (dd > -0.15),
        "섞기: 50>200 또는 52주 −15% 이내": (C.sma(c, 50) > m200) | (dd > -0.15),
    }
    out = {k: v.astype(float).where(ready, 0).fillna(0) for k, v in b.items()}
    vote = (c > m250).astype(float) + (C.sma(c, 50) > m200) + (dd > -0.15)
    out["섞기: 세 신호 투표(250일선·50>200·−15%) 비중"] = (vote / 3).where(ready, 0).fillna(0)
    out["섞기: 250일선 + 변동성 맞추기"] = ((c > m250).astype(float) * (0.20 / vol20).clip(upper=1)).where(ready, 0).fillna(0)
    return out


def tri(f, vix_series):
    g = f.copy()
    g["VIX"] = vix_series
    W, st = C.tripod(g)
    return W.fillna(0)


def run_index(t, lo="1990-01-01", krw=True):
    f = frame(t)
    R = {L: data.synth(f, L) for L in (1, 2, 3)}
    rc = data.cash_ret(f)
    fx = f["krw_per_unit"]
    vix_ref = D["ichi"]["macro"]["VIX"].shift(-1)
    first = max(pd.Timestamp(lo), f.index[0] + pd.Timedelta(days=440))
    rows = []

    def ev(nm, L, W, RR):
        r, Wl = C.nav(W, RR, rc)
        out = {"지수": t, "이름": NAME[t], "상품": f"{L}배", "규칙": nm}
        dl = C.dca_windows(r, f.index, first=str(first.date()))
        out.update({f"현지 {k}": v for k, v in C.dist(dl).items() if k in ("구간 수", "중간값", "하위 10%", "최악", "원금 미달 확률")})
        if krw and f["cur"].iloc[0] != "KRW":
            rk = (1 + r).cumprod() * fx.ffill()
            rk = rk.pct_change().fillna(0)
            dk = C.dca_windows(rk, f.index, first=str(first.date()))
        else:
            dk = dl
        out.update({f"원화 {k}": v for k, v in C.dist(dk).items() if k in ("중간값", "하위 10%", "최악", "원금 미달 확률")})
        out.update(C.lump_metrics(r, rc, lo=first))
        rows.append(out)

    for L in (1, 2, 3):
        ev("브레이크 없음", L, pd.DataFrame({L: pd.Series(1.0, index=f.index)}), pd.DataFrame({L: R[L]}))
    for nm, w in rules(f, vix_ref).items():
        for L in (2, 3):
            ev(nm, L, pd.DataFrame({L: w}), pd.DataFrame({L: R[L]}))
    RR = pd.DataFrame({1: R[1], 2: R[2], 3: R[3]})
    ev("3단 감속(VIX)", 3, tri(f, f["VIX"]), RR)
    if f["cur"].iloc[0] != "USD" or t in ("^RUT",):
        ev("3단 감속(그 지수 변동성)", 3, tri(f, local_vix(f, vix_ref).rolling(1).mean()), RR)
    g = f.copy()
    W = tri(f, f["VIX"])
    baa_up = ((f["BAA10Y"] - f["BAA10Y"].shift(63)) > 0.5).reindex(W.index).fillna(False)
    W2 = W.copy()
    W2[baa_up.values] = 0.0
    ev("섞기: 3단 감속 + 신용 스프레드 급등이면 현금", 3, W2, RR)
    return rows


if __name__ == "__main__":
    allr = []
    for t in TICK:
        allr += run_index(t)
        print(t, "완료", flush=True)
    X = pd.DataFrame(allr)
    X.to_csv(OUT / "x_by_index.csv", index=False, encoding="utf-8-sig")
    # 요약: 규칙·상품별로 지수 11개에서
    base = X[X["규칙"] == "브레이크 없음"].set_index(["지수", "상품"])
    s = []
    for (rule, prod), g in X.groupby(["규칙", "상품"], sort=False):
        g = g.set_index("지수")
        b = base.xs(prod, level="상품") if prod in base.index.get_level_values(1) else None
        row = {"규칙": rule, "상품": prod, "지수 수": len(g),
               "원금 미달 확률 중앙값(현지)": g["현지 원금 미달 확률"].median(),
               "원금 미달 확률 중앙값(원화)": g["원화 원금 미달 확률"].median(),
               "하위 10% 중앙값(원화, 만 원)": g["원화 하위 10%"].median() / 1e4,
               "중간값 중앙값(원화, 만 원)": g["원화 중간값"].median() / 1e4,
               "샤프 중앙값": g["샤프"].median(), "최대낙폭 중앙값": g["최대낙폭"].median(), "연수익률 중앙값": g["연수익률"].median()}
        if b is not None and rule != "브레이크 없음":
            bb = b.loc[g.index]
            row["무조건 적립보다 원금 미달 낮은 지수"] = f"{(g['원화 원금 미달 확률'] < bb['원화 원금 미달 확률']).sum()}/{len(g)}"
            row["무조건 적립보다 중간값 높은 지수"] = f"{(g['원화 중간값'] > bb['원화 중간값']).sum()}/{len(g)}"
            row["무조건 적립보다 샤프 높은 지수"] = f"{(g['샤프'] > bb['샤프']).sum()}/{len(g)}"
        s.append(row)
    pd.DataFrame(s).to_csv(OUT / "x_summary.csv", index=False, encoding="utf-8-sig")

    # S&P500 1950~1989 표본 밖 (VIX 없음 → 이동평균·낙폭 규칙만)
    f = frame("^GSPC")
    f = f[(f.index >= pd.Timestamp("1948-01-01")) & (f.index < pd.Timestamp("2000-01-01"))]
    R = {L: data.synth(f, L) for L in (1, 2, 3)}
    rc = data.cash_ret(f)
    oos = []
    for L in (1, 2, 3):
        r, _ = C.nav(pd.DataFrame({L: pd.Series(1.0, index=f.index)}), pd.DataFrame({L: R[L]}), rc)
        oos.append({"상품": f"{L}배", "규칙": "브레이크 없음", **C.dist(C.dca_windows(r, f.index, first="1950-01-01")),
                    **C.lump_metrics(r, rc, lo=pd.Timestamp("1950-01-03"))})
    c = f["c"]
    rr = {"200일선": c > C.sma(c, 200), "250일선": c > C.sma(c, 250), "50일선 > 200일선": C.sma(c, 50) > C.sma(c, 200),
          "52주 고점 −15% 이내": C.dd52(c) > -0.15, "10개월선": C.month_end_ma(c) > 0}
    for n in (150, 200, 225, 250, 275, 300):
        rr[f"{n}일선(이동)"] = c > C.sma(c, n)
    for nm, w in rr.items():
        w = w.astype(float).where(C.sma(c, 300).notna(), 0).fillna(0)
        for L in (2, 3):
            r, Wl = C.nav(pd.DataFrame({L: w}), pd.DataFrame({L: R[L]}), rc)
            oos.append({"상품": f"{L}배", "규칙": nm, **C.dist(C.dca_windows(r, f.index, first="1950-01-01")),
                        **C.lump_metrics(r, rc, Wl, lo=pd.Timestamp("1950-01-03"))})
    pd.DataFrame(oos).to_csv(OUT / "x_sp_1950_1989.csv", index=False, encoding="utf-8-sig")
    print("저장 완료")
