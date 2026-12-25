# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 4) 실행: 본 검증 + 반박 3가지 + 데이터 검사. 결과는 results/ 에 저장.
순서: python data.py → python signals.py → python run.py → python events.py → python build_report.py
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from backtest import Market, metrics, monthly, nw_t, yearly  # noqa: E402
import signals  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
CYC, STB = 3, 1
KR_CYC_SECTORS = {"IT", "전기·전자", "소재", "화학", "금속", "비금속", "에너지", "산업재", "기계·장비", "운송장비·부품",
                  "건설", "운송·창고", "종이·목재"}
US_CYC_SECTORS = {"IT", "소재", "에너지", "산업재", "경기소비재"}


def rnd(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def tercile_set(M, col, group, cost_mult=1.0):
    out = {}
    for k in (1, 2, 3):
        out[k] = M.run(M.sort_picks(col, group, 3, k), cost_mult)
    return out


def ls(a, b):
    j = pd.concat([a, b], axis=1).fillna(0)
    return j.iloc[:, 0] - j.iloc[:, 1]


def main_block(M, mk, cost_mult=1.0, tag="기본"):
    bench = M.bench_px.pct_change()
    rows, series = [], {}
    allp = {t: g["code"].tolist() for t, g in M.panel.groupby("t")}
    cycp = {t: g.loc[g["cyc_t"] == CYC, "code"].tolist() for t, g in M.panel.groupby("t")}
    r_all = M.run(allp, cost_mult)
    r_cyc = M.run(cycp, cost_mult)
    series["유니버스 동일가중"] = r_all[0]
    series["경기순환주 동일가중"] = r_cyc[0]
    rows.append(dict(구분="유니버스 동일가중", **rnd(metrics(*r_all[:1], bench, r_all[1], r_all[2]))))
    rows.append(dict(구분="경기순환주 동일가중", **rnd(metrics(r_cyc[0], bench, r_cyc[1], r_cyc[2]))))
    for grp, gname in [(CYC, "경기순환주"), (STB, "안정주")]:
        base = r_cyc[0] if grp == CYC else M.run({t: g.loc[g["cyc_t"] == STB, "code"].tolist() for t, g in M.panel.groupby("t")}, cost_mult)[0]
        for col, cname in [("acc", "가속도"), ("g", "증가 폭"), ("ey", "이익수익률(PER 역수)")]:
            T = tercile_set(M, col, grp, cost_mult)
            for k in (1, 2, 3):
                rows.append(dict(구분=f"{gname} · {cname} {['', '하위', '중간', '상위'][k]} 1/3",
                                 **rnd(metrics(T[k][0], base, T[k][1], T[k][2]))))
                series[f"{gname}_{col}_T{k}"] = T[k][0]
            s = ls(T[3][0], T[1][0])
            series[f"{gname}_{col}_LS"] = s
            rows.append(dict(구분=f"{gname} · {cname} 상위−하위(롱숏)", **rnd(metrics(s, base))))
    # 타이밍: 경기순환주 중 가속도 > 0 만
    tp = M.filter_picks(lambda g: g["acc"] > 0, CYC)
    r_t = M.run(tp, cost_mult)
    series["경기순환주 가속 중만 보유"] = r_t[0]
    rows.append(dict(구분="경기순환주 · 가속도>0 만 보유", **rnd(metrics(r_t[0], r_cyc[0], r_t[1], r_t[2]))))
    tn = M.filter_picks(lambda g: g["acc"] <= 0, CYC)
    r_n = M.run(tn, cost_mult)
    series["경기순환주 감속 중"] = r_n[0]
    rows.append(dict(구분="경기순환주 · 가속도≤0 (참고)", **rnd(metrics(r_n[0], r_cyc[0], r_n[1], r_n[2]))))
    df = pd.DataFrame(rows)
    df.insert(0, "시장", mk)
    df.insert(1, "조건", tag)
    return df, series, bench


def fama_macbeth(M, group):
    """다음 달 수익 ~ 가속도 + 증가 폭 + 이익수익률 + 모멘텀 + 규모 (월별 횡단면, 표준화)."""
    me = M.me
    fwd = (me.shift(-1) / me - 1).stack().rename("fwd").reset_index()
    fwd.columns = ["t", "code", "fwd"]
    P = M.panel.merge(fwd, on=["t", "code"], how="inner")
    P = P[P["cyc_t"] == group]
    cols = ["acc", "g", "ey", "mom", "size"]
    B = []
    for t, g in P.groupby("t"):
        g = g.dropna(subset=cols + ["fwd"])
        if len(g) < 30:
            continue
        X = g[cols].apply(lambda s: (s.rank(pct=True) - 0.5))       # 순위 표준화(극단값 영향 제거)
        y = g["fwd"].clip(g["fwd"].quantile(0.01), g["fwd"].quantile(0.99)).values
        b = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X.values]), y, rcond=None)[0]
        B.append(b[1:])
    B = pd.DataFrame(B, columns=cols)
    out = {}
    for c in cols:
        b, t = nw_t(B[c].values, None)
        out[c] = dict(평균계수=round(float(b[0]), 5), t값=round(float(t[0]), 2))
    return out, len(B)


def factor_reg(M, mk, s):
    """롱숏 월수익 요인 회귀. 미국: FF 6요인. 한국: 같은 유니버스에서 만든 시장·규모·이익수익률·모멘텀."""
    m = monthly(s)
    if mk == "us":
        f = pd.read_pickle((Path(os.environ.get("QUANT_HOME", "quant")) / "cache" / "druck13f" / "ff6_daily.pkl"))
        F = (1 + f[["Mkt-RF", "SMB", "HML", "MOM", "RMW", "CMA"]]).resample("ME").prod() - 1
    else:
        F = {}
        allp = {t: g["code"].tolist() for t, g in M.panel.groupby("t")}
        F["시장"] = monthly(M.run(allp)[0])
        for col, nm, hi_good in [("size", "규모(소형−대형)", False), ("ey", "이익수익률(고−저)", True), ("mom", "모멘텀(고−저)", True)]:
            hi = monthly(M.run(M.sort_picks(col, None, 3, 3))[0])
            lo = monthly(M.run(M.sort_picks(col, None, 3, 1))[0])
            F[nm] = (hi - lo) if hi_good else (lo - hi)
        F = pd.DataFrame(F)
    j = pd.concat([m.rename("y"), F], axis=1).dropna()
    b, t = nw_t(j["y"].values, j.drop(columns="y").values)
    names = ["알파(월)"] + list(j.columns[1:])
    return {n: dict(계수=round(float(x), 4), t값=round(float(y), 2)) for n, x, y in zip(names, b, t)}, len(j)


def data_checks(M, mk, s, bench):
    lim = pd.Series(np.where(M.R.index < "2015-06-15", 0.15, 0.30), index=M.R.index)
    used = set(M.panel["code"])
    R = M.R[[c for c in M.R.columns if c in used]].loc[M.me.index[0]:]
    # 호가 단위 반올림으로 상한가가 30.1%처럼 찍히는 것은 오류가 아니므로 0.5%p 여유
    over = int((R.abs().gt(lim.reindex(R.index) + 0.005, axis=0)).sum().sum()) if mk == "kr" else int((R.abs() > 0.5).sum().sum())
    raw_over = int((R.abs().gt(lim.reindex(R.index), axis=0)).sum().sum()) if mk == "kr" else over
    top = s.sort_values(ascending=False).head(5)
    bot = s.sort_values().head(5)
    vol_ratio = s.std() / bench.reindex(s.index).std()
    # 최대 상승일·하락일 원인 종목
    def cause(day):
        t = M.me.index[M.me.index < day][-1]
        names = [x for x in M.sort_picks("acc", CYC, 3, 3).get(t, [])]
        r = M.R.loc[day, [x for x in names if x in M.R.columns]].dropna().sort_values()
        return {"하락최대": r.head(2).round(3).to_dict(), "상승최대": r.tail(2).round(3).to_dict()}
    return dict(가격제한폭초과건수=over, 반올림포함초과=raw_over, 기준=("±15%/±30%" if mk == "kr" else "하루 ±50%"),
                상위5일={str(k.date()): round(v, 4) for k, v in top.items()},
                하위5일={str(k.date()): round(v, 4) for k, v in bot.items()},
                변동성배수=round(float(vol_ratio), 2),
                최대상승일원인=cause(top.index[0]), 최대하락일원인=cause(bot.index[0]))


def robust(mk, M0):
    rows = []
    base = None

    def add(tag, M, cm=1.0, start=None, end=None, col="acc", group=CYC, excl=None):
        T1 = M.run(M.sort_picks(col, group, 3, 1), cm)[0]
        T3 = M.run(M.sort_picks(col, group, 3, 3), cm)[0]
        cy = M.run({t: g.loc[g["cyc_t"] == group, "code"].tolist() for t, g in M.panel.groupby("t")}, cm)[0]
        tp = M.run(M.filter_picks(lambda g: g[col] > 0, group), cm)[0]
        s = ls(T3, T1)
        sel = lambda v: v[(v.index >= (start or "1900")) & (v.index <= (end or "2100"))]  # noqa: E731
        sx = lambda v: v[~v.index.year.isin(excl)] if excl else v  # noqa: E731
        s_, T3_, cy_, tp_ = sx(sel(s)), sx(sel(T3)), sx(sel(cy)), sx(sel(tp))
        ms, mt, mc, mp = metrics(s_), metrics(T3_), metrics(cy_), metrics(tp_)
        a = metrics(T3_, cy_)
        rows.append(dict(시장=mk, 조건=tag, 롱숏CAGR=round(ms["CAGR"], 4), 롱숏샤프=round(ms["샤프"], 2),
                         상위CAGR=round(mt["CAGR"], 4), 경기순환주CAGR=round(mc["CAGR"], 4),
                         상위알파t=round(a["알파t"], 2), 가속만보유CAGR=round(mp["CAGR"], 4), 가속만보유MDD=round(mp["MDD"], 3),
                         경기순환주MDD=round(mc["MDD"], 3)))

    add("기본", M0)
    add("비용 2배", M0, cm=2.0)
    mid = "2022-12-31" if mk == "kr" else "2018-12-31"
    add(f"앞 절반(~{mid[:4]})", M0, end=mid)
    add(f"뒤 절반({int(mid[:4]) + 1}~)", M0, start=mid)
    add("2025·2026 제외", M0, excl=[2025, 2026])
    add("2020 제외(코로나)", M0, excl=[2020])
    add("2분기 가속(acc2)", M0, col="acc2")
    add("% 증가율 가속(accp)", M0, col="accp")
    signals.build(mk, lag_m=3)
    M3 = Market(mk, lag_m=3)
    add("신호 3개월 더 늦게", M3)
    # 업종표 기준 경기순환주(상장 중인 종목만 업종이 있음 → 생존편향 주의)
    Ms = Market(mk)
    if mk == "us":
        Ms.panel["cyc_t"] = np.where(Ms.panel["sector"].isin(US_CYC_SECTORS), CYC, STB)
    else:
        L = pd.read_csv((Path(os.environ.get("QUANT_HOME", "quant")) / "cache" / "larry" / "listing_info_v4.csv"), dtype=str).drop_duplicates("code").set_index("code")
        sec = Ms.panel["code"].map(L["sector"])
        Ms.panel["cyc_t"] = np.where(sec.isin(KR_CYC_SECTORS), CYC, np.where(sec.notna() & (sec != "없음"), STB, 0))
    add("업종표로 경기순환주 정의", Ms)
    return pd.DataFrame(rows)


def main():
    allrows, rob, out = [], [], {}
    for mk in ["kr", "us"]:
        M = Market(mk)
        df, S, bench = main_block(M, mk)
        allrows.append(df)
        df2, _, _ = main_block(M, mk, cost_mult=2.0, tag="비용 2배")
        allrows.append(df2)
        pd.DataFrame(S).to_pickle(RES / f"{mk}_series.pkl")
        fm_c, n1 = fama_macbeth(M, CYC)
        fm_s, n2 = fama_macbeth(M, STB)
        fr, n3 = factor_reg(M, mk, S["경기순환주_acc_LS"])
        fr_t, _ = factor_reg(M, mk, ls(S["경기순환주 가속 중만 보유"], S["경기순환주 동일가중"]))
        dc = data_checks(M, mk, S["경기순환주_acc_T3"], bench)
        yr = pd.DataFrame({k: yearly(S[k].dropna()) for k in ["경기순환주_acc_T3", "경기순환주_acc_T1", "경기순환주 동일가중",
                                                              "경기순환주 가속 중만 보유", "경기순환주_ey_T3", "경기순환주_ey_T1", "유니버스 동일가중"]})
        yr.to_csv(RES / f"{mk}_yearly.csv", encoding="utf-8-sig")
        # 소수 종목 쏠림: 상위 1/3 포트 기여 상위 10종목
        conc = contrib(M)
        out[mk] = dict(fama_macbeth_경기순환주=fm_c, fama_macbeth_안정주=fm_s, FM월수=n1,
                       시세보정=M.fixes, 요인회귀_롱숏=fr, 요인회귀_타이밍초과=fr_t, 요인월수=n3, 데이터검사=dc, 기여상위=conc,
                       기간=[str(M.me.index[0].date()), str(M.days[-1].date())],
                       월평균종목=round(float(M.panel.groupby("t").size().mean()), 1),
                       경기순환주월평균=round(float(M.panel[M.panel.cyc_t == CYC].groupby("t").size().mean()), 1),
                       상장폐지포함종목=int(M.panel["code"].nunique()))
        rob.append(robust(mk, M))
        print(mk, "완료")
    pd.concat(allrows).to_csv(RES / "main_table.csv", index=False, encoding="utf-8-sig")
    pd.concat(rob).to_csv(RES / "robust_table.csv", index=False, encoding="utf-8-sig")
    json.dump(out, open(RES / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)


def contrib(M):
    """경기순환주 가속 상위 1/3: 종목별 누적 기여(월 수익 × 비중 합) 상위 10."""
    picks = M.sort_picks("acc", CYC, 3, 3)
    me = M.me
    fwd = me.shift(-1) / me - 1
    c = {}
    for t, names in picks.items():
        if not names or t not in fwd.index:
            continue
        r = fwd.loc[t, [x for x in names if x in fwd.columns]].fillna(0)
        for k, v in (r / len(names)).items():
            c[k] = c.get(k, 0) + v
    s = pd.Series(c).sort_values(ascending=False)
    tot = s.sum()
    return dict(상위10={k: round(v, 3) for k, v in s.head(10).items()}, 전체합=round(float(tot), 3),
                상위10비중=round(float(s.head(10).sum() / tot), 3) if tot else None)


if __name__ == "__main__":
    main()
