# -*- coding: utf-8 -*-
"""보완 3회차 (가): 신경망이 크게 본 '거래대금 고름' 신호를 그림과 무관하게 직접 검증
거래대금 고름(evN) = 최근 N거래일(거래한 날만) 평균 거래대금 ÷ 같은 기간 최대 거래대금. 1에 가까우면 급증일 없이 고름.
표본: cc_lib.samples 와 같은 주간 표본(d, code, 유니버스 동일), 2001~. 신호는 d 종가까지, 진입 d+1 종가.
1) 특징별 IC(다음 5·21일), 연도별 IC
2) 월 마지막 표본일 Fama-MacBeth: 다음 21일 수익 순위 ~ ev20 + 통제(20일 변동성·20일 수익·5일 수익·20일 최대 일간 수익·거래대금 수준·거래대금 급증
   (+ 한국: 회전율 = 20일 평균 거래대금 ÷ 직전 월말 시가총액))  → ev20 계수 t, 앞(~2012)/뒤(2013~)
3) 전략(월간, 엔진): ev20·ev60 하위 10% 제외 / 상위 10% / ev20+저변동 하위 10% 제외, 비용 2배, 요인 회귀(매수·롱숏)
4) 쏠림 점검(기준 포함): 상위 10% 에서 수익 상위 5% 종목-달 뺀 초과 − 유니버스 전체에서 같은 방식으로 뺀 값
출력: results/4_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import cc_lib as C
import eval_common as EC

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
CB = C.CB


def panel_feats(name):
    mk = EC.mk_of(name)
    meta = EC._META[name]
    Cp = mk["C"].astype("float64")
    A = mk["AMT"].where(Cp.notna() & (mk["AMT"] > 0))          # 거래한 날만
    R = mk["R"].astype("float64")
    out = {}
    for n in (20, 60):
        mn = A.rolling(n, min_periods=int(n * 0.75)).mean()
        mx = A.rolling(n, min_periods=int(n * 0.75)).max()
        out[f"ev{n}"] = mn / mx
    out["lvl20"] = np.log(A.rolling(20, min_periods=15).mean())
    out["max20"] = R.rolling(20, min_periods=15).max()
    dates = pd.DatetimeIndex(sorted(meta["d"].unique()))
    rows = []
    for k, P in out.items():
        s = P.reindex(dates).stack().rename(k)
        rows.append(s)
    F = pd.concat(rows, axis=1).reset_index()
    F.columns = ["d", "code"] + list(out.keys())
    df = meta.merge(F, on=["d", "code"], how="left")
    if name == "KR":
        mc = pd.read_pickle(C.STRAT / "dual_momentum" / "work" / "mcap_kr.pkl")      # 월말 시가총액(행 = 월말)
        mc.index = pd.to_datetime(mc.index).to_period("M")
        a20 = A.rolling(20, min_periods=15).mean().reindex(dates)
        prevm = (dates.to_period("M") - 1)
        mcd = mc.reindex(prevm)
        mcd.index = dates
        turn = (a20 / mcd.reindex(columns=a20.columns)).stack().rename("turn").reset_index()
        turn.columns = ["d", "code", "turn"]
        df = df.merge(turn, on=["d", "code"], how="left")
    return df


def ic_t(ic):
    ic = ic.dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), len(ic)


def with_score(pr, s):
    b = pr.copy()
    b["p"] = s
    return b[b["p"].notna()].reset_index(drop=True)


def fm(df, ycol, xcols):
    rows = []
    for d, g in df.groupby("d"):
        g = g.dropna(subset=[ycol] + xcols)
        if len(g) < 100:
            continue
        y = g[ycol].rank(pct=True).values - 0.5
        Xf = np.column_stack([g[c].rank(pct=True).values - 0.5 for c in xcols] + [np.ones(len(g))])
        b, *_ = np.linalg.lstsq(Xf, y, rcond=None)
        rows.append(dict(zip(xcols, b[:-1]), d=d))
    return pd.DataFrame(rows).set_index("d")


ic_rows, fm_rows, items, cut_rows, fac_rows = [], [], [], [], []
DF = {}
for name in ["KR", "US"]:
    df = panel_feats(name)
    DF[name] = df
    C.p(f"  [{name}] 특징 {len(df):,}행, ev20 결측 {df['ev20'].isna().mean():.2%}, ev20 분위 1/50/99%: "
        + " / ".join(f"{v:.3f}" for v in df["ev20"].quantile([0.01, 0.5, 0.99])))
    feats = ["ev20", "ev60", "lvl20", "max20", "vol20", "r20", "r5", "vsurge"] + (["turn"] if name == "KR" else [])
    for c in feats:
        for tg in ("ret", "ret21"):
            m_, t_, n_ = ic_t(C.ic_series(df.assign(sc=df[c]), "sc", tg))
            ic_rows.append({"시장": name, "구분": "단독", "점수": c, "목표": tg, "IC": m_, "t": t_, "날짜 수": n_})
    ic = C.ic_series(df.assign(sc=df["ev20"]), "sc", "ret21")
    for y, s in ic.groupby(ic.index.year):
        m_, t_, n_ = ic_t(s)
        ic_rows.append({"시장": name, "구분": "연도", "점수": f"ev20 {y}", "목표": "ret21", "IC": m_, "t": t_, "날짜 수": n_})
    # Fama-MacBeth (월 마지막 표본일만, 다음 21일 → 겹치지 않음)
    mp = CB.month_points(df.assign(p=df["ev20"]))
    ctrl = ["vol20", "r20", "r5", "max20", "lvl20", "vsurge"] + (["turn"] if name == "KR" else [])
    for lab, xc in [("ev20 단독", ["ev20"]), ("ev20 + 통제 전부", ["ev20"] + ctrl), ("통제만", ctrl),
                    ("ev60 + 통제 전부", ["ev60"] + ctrl)]:
        co = fm(mp, "ret21", xc)
        for c in xc:
            s = co[c]
            fm_rows.append({"시장": name, "모형": lab, "특징": c, "평균 계수": s.mean(), "t": s.mean() / s.std() * np.sqrt(len(s)),
                            "앞 t": (lambda x: x.mean() / x.std() * np.sqrt(len(x)))(s[s.index < "2013-01-01"]),
                            "뒤 t": (lambda x: x.mean() / x.std() * np.sqrt(len(x)))(s[s.index >= "2013-01-01"]), "달 수": len(s)})
        k = xc[0]
        r = [x for x in fm_rows if x["시장"] == name and x["모형"] == lab and x["특징"] == k][0]
        C.p(f"  [FM] {name} {lab}: {k} 계수 {r['평균 계수']:+.4f} t {r['t']:.2f} (앞 {r['앞 t']:.2f} / 뒤 {r['뒤 t']:.2f}, {r['달 수']}달)")
    M_ = {"freq": "M", "target": "ret21"}
    e20 = with_score(df, df["ev20"])
    e60 = with_score(df, df["ev60"])
    comb = with_score(df, df.groupby("d")["ev20"].rank(pct=True) + (-df["vol20"]).groupby(df["d"]).rank(pct=True))
    lowv = with_score(df, -df["vol20"])
    items += [("거래대금 고름20 하위10 제외 월간", name, e20, {"q": 0.9, **M_}),
              ("거래대금 고름20 상위10 월간", name, e20, dict(M_)),
              ("거래대금 고름20 상위30 월간", name, e20, {"q": 0.3, **M_}),
              ("거래대금 고름60 하위10 제외 월간", name, e60, {"q": 0.9, **M_}),
              ("거래대금 고름60 상위10 월간", name, e60, dict(M_)),
              ("고름20+저변동 하위10 제외 월간", name, comb, {"q": 0.9, **M_}),
              ("고름20+저변동 상위10 월간", name, comb, dict(M_)),
              ("저변동 하위10 제외 월간(2001~)", name, lowv, {"q": 0.9, **M_})]
    # 쏠림 점검(기준 포함)
    mpp = mp[mp["ret21"].notna()].copy()
    mpp["ex"] = mpp["ret21"] - mpp.groupby("d")["ret21"].transform("mean")
    mpp["q"] = mpp.groupby("d")["ev20"].rank(pct=True, ascending=False)
    cut_all = mpp.groupby("d")["ex"].transform(lambda s: s.quantile(0.95))
    base_trim = mpp[mpp["ex"] < cut_all].groupby("d")["ex"].mean()
    sel = mpp[mpp["q"] <= 0.1].copy()
    cut_sel = sel.groupby("d")["ex"].transform(lambda s: s.quantile(0.95))
    g_all = sel.groupby("d")["ex"].mean()
    g_trim = sel[sel["ex"] < cut_sel].groupby("d")["ex"].mean()
    diff = (g_trim - base_trim.reindex(g_trim.index))
    for lab, g in [("상위10 전체 − 유니버스", g_all), ("상위10 수익 상위 5% 뺌 − 유니버스 같은 방식 뺌", diff)]:
        cut_rows.append({"시장": name, "점수": "ev20", "구분": lab, "월 평균": g.mean(), "t": g.mean() / g.std() * np.sqrt(len(g)), "달 수": len(g)})
    C.p(f"  [{name}] 1·2·4 끝 {time.time() - t0:.0f}초")

df_ = EC.run("4", items, cost_mults=(1.0, 2.0), log=C.p)
pd.DataFrame(ic_rows).to_csv(C.OUT / "4_IC.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(fm_rows).to_csv(C.OUT / "4_FM.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(cut_rows).to_csv(C.OUT / "4_쏠림.csv", index=False, encoding="utf-8-sig")
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    f, fcols = CB.factors(mk)
    df = DF[name]
    e20 = with_score(df, df["ev20"])
    for lab, kw in [("거래대금 고름20 하위10 제외 월간", {"q": 0.9, "freq": "M"}), ("거래대금 고름20 상위10 월간", {"freq": "M"})]:
        start = e20["d"].min()
        met, res, W, WS = C.evaluate(mk, e20, EC.ew_of(name, start), lab, **kw)
        r = res["ret"][res["ret"].index >= start]
        row = CB.freg(r, f, fcols)
        Rr = mk["R"].astype("float64").fillna(0.0)
        resl = C.E.backtest(Rr, mk["rf"], W, cost=0.0, end=mk["U"].index[-1])
        resb = C.E.backtest(Rr, mk["rf"], WS, cost=0.0, end=mk["U"].index[-1])
        ls = (resl["ret"] - resb["ret"].reindex(resl["ret"].index).fillna(0))
        ls = ls[ls.index >= start]
        row2 = CB.freg(ls, f, fcols, excess=False)
        fac_rows += [{"시장": name, "설정": lab, "대상": "매수(비용 뒤)", **row}, {"시장": name, "설정": lab, "대상": "롱숏(비용 전)", **row2}]
        C.p(f"  [요인] {name} {lab}: 매수 알파 {row['알파(연)']:+.1%} (t {row['알파t']:.2f}) / 롱숏 알파 {row2['알파(연)']:+.1%} (t {row2['알파t']:.2f}) "
            + " ".join(f"{c} {row2[c]:+.2f}({row2[c + '_t']:.1f})" for c in fcols))
pd.DataFrame(fac_rows).to_csv(C.OUT / "4_요인회귀.csv", index=False, encoding="utf-8-sig")
for r in ic_rows:
    if r["구분"] == "단독":
        C.p(f"  [IC] {r['시장']} {r['점수']} → {r['목표']}: {r['IC']:+.4f} (t {r['t']:.2f})")
for r in cut_rows:
    C.p(f"  [쏠림] {r['시장']} {r['구분']}: 월 {r['월 평균']:+.2%} (t {r['t']:.2f})")
C.p(f"끝 {time.time() - t0:.0f}초")
