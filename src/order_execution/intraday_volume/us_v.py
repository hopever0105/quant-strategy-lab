# -*- coding: utf-8 -*-
"""S-004 미국 확인: us_price_60m (야후 60분봉 09:30~15:30 7개) + 일봉 거래량(us_price)
구간 7개: 09:30, 10:30, 11:30, 12:30, 13:30, 14:30, [15:30~16:00 봉 + 마감 경매(일봉 − 시봉 합)]
유니버스: 2024년 평균 거래대금 상위 400 티커 중, 그날 전날까지 20일 평균 거래대금 상위 200 (현재 상장 종목만 → 생존편향 있음)
최종 설정(한국에서 고른 것) 그대로: 기준_평균40·기준_평균20·LGBM_기본·CNN_기본. 학습 ~2025-06-30, 검증 2025-07-01~
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_v  # noqa: E402
import model_v as M  # noqa: E402
import run_v as R  # noqa: E402

CACHE = HERE / "cache"
RES = HERE / "results"


def build():
    fn = CACHE / "panel_us.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    c = data_v._db()
    try:
        top = pd.read_sql("SELECT `티커` tk, AVG(`종가`*`거래량`) dv FROM us_price_60m WHERE `일시`>='2024-01-01' AND `일시`<'2025-01-01' "
                          "GROUP BY `티커` ORDER BY dv DESC LIMIT 400", c).tk.tolist()
        q = ",".join(f"'{t}'" for t in top)
        h = pd.read_sql(f"SELECT `일시` t, `티커` code, `고가` h, `저가` l, `종가` c, `거래량` v FROM us_price_60m WHERE `티커` IN ({q})", c)
        dly = pd.read_sql(f"SELECT `날짜` d, `티커` code, `종가` c, `거래량` v FROM us_price WHERE `티커` IN ({q}) AND `날짜`>='2023-12-01'", c)
        gs = pd.read_sql("SELECT `날짜` d, `종가` c FROM macro_price WHERE `티커`='^GSPC' AND `날짜`>='2023-06-01'", c)
    finally:
        c.close()
    h["t"] = pd.to_datetime(h.t)
    h["d"] = h.t.dt.normalize()
    h["b"] = h.t.dt.hour - 9
    h = h[(h.b >= 0) & (h.b <= 6) & (h.c > 0)]
    h["px"] = (h.h + h.l + h.c) / 3
    V = h.pivot_table(index=["d", "code"], columns="b", values="v", aggfunc="sum").reindex(columns=range(7))
    P = h.pivot_table(index=["d", "code"], columns="b", values="px", aggfunc="last").reindex(columns=range(7))
    dly["d"] = pd.to_datetime(dly.d)
    dly = dly.set_index(["d", "code"])
    V = V.join(dly.rename(columns={"c": "dc", "v": "dv"}), how="inner")
    hv = V[list(range(7))].sum(1)
    auc = V.dv - hv
    ok = V[list(range(7))].notna().all(1) & (V[0] > 0) & (auc >= 0) & P.reindex(V.index).notna().all(1)
    V, P2 = V[ok], P.reindex(V.index)[ok]
    vol7 = V[list(range(7))].values.copy()
    vol7[:, 6] = vol7[:, 6] + auc[ok].values                       # 마지막 30분 + 마감 경매
    px7 = P2.values.copy()
    w = np.column_stack([V[6].values, auc[ok].values])
    px7[:, 6] = (w[:, 0] * P2[6].values + w[:, 1] * V.dc.values) / np.clip(w.sum(1), 1, None)
    days = sorted(V.index.get_level_values(0).unique())
    codes = sorted(V.index.get_level_values(1).unique())
    di = pd.Index(days).get_indexer(V.index.get_level_values(0))
    ci = pd.Index(codes).get_indexer(V.index.get_level_values(1))
    D, C = len(days), len(codes)
    vol = np.full((D, C, 7), np.nan); vol[di, ci] = vol7
    px = np.full((D, C, 7), np.nan); px[di, ci] = px7
    val = np.full((D, C), np.nan); val[di, ci] = (vol7 * px7).sum(1)
    avg = pd.DataFrame(val, index=days, columns=codes).rolling(20, min_periods=15).mean().shift(1)
    uni = (avg.rank(axis=1, ascending=False) <= 200).values & ~np.isnan(val)
    gs["d"] = pd.to_datetime(gs.d)
    g = gs.set_index("d").c.sort_index().pct_change()
    dd = pd.DatetimeIndex(days)
    ks_prev = g.reindex(dd.union(g.index)).shift(1).reindex(dd).values
    out = dict(days=dd, codes=codes, vol=vol, px=px, val=val, uni=uni, ks_prev=ks_prev, nq_prev=ks_prev,
               cal=data_v.calendar(days), check_src={}, dropped=dict(전체=int(len(ok)), 남은=int(ok.sum())),
               ks_level=gs.set_index("d").c)
    pd.to_pickle(out, fn)
    return out


def main():
    Pn = build()
    tot = np.nansum(Pn["vol"], 2)
    sh = Pn["vol"] / np.where(tot > 0, tot, np.nan)[..., None]
    valid = np.isfinite(sh).all(2)
    sh[~valid] = np.nan
    Pn.update(sh=sh, valid=valid, good_day=(valid & Pn["uni"]).sum(1) >= 50, tot=np.where(valid, tot, np.nan))
    f = M.features(Pn)
    di, ci = M.sample_index(Pn, f)
    sp = M.split_masks(Pn, di)
    U = Pn["uni"] & valid
    chk = {"기간": f"{Pn['days'][0].date()}~{Pn['days'][-1].date()}", "티커": len(Pn["codes"]), "남은/전체 종목일": f"{Pn['dropped']['남은']}/{Pn['dropped']['전체']}",
           "학습표본": int(sp["learn"].sum()), "검증표본": int(sp["oos"].sum())}
    for b in range(7):
        chk[f"평균비율_{b}"] = round(float(np.nanmean(sh[..., b][U])) * 100, 2)
    print(chk)
    cache, rows = {}, []
    cfgs = {"기준_평균20": dict(name="기준_평균20", fam="base", key="m20"), "기준_평균40": dict(name="기준_평균40", fam="base", key="m40"),
            "LGBM_기본": dict(name="LGBM_기본", fam="lgbm"), "CNN_기본": dict(name="CNN_기본", fam="cnn")}
    L = {}
    for nm, c in cfgs.items():
        P = R.predict(c, Pn, f, di, ci, sp["learn"], sp["oos"], cache)
        L[nm] = M.evaluate(Pn, di[sp["oos"]], ci[sp["oos"]], P)
    for nm in cfgs:
        d1, t1 = M.dm_test(Pn, di[sp["oos"]], L["기준_평균20"][0], L[nm][0])
        d2, t2 = M.dm_test(Pn, di[sp["oos"]], L["기준_평균20"][1], L[nm][1])
        rows.append(dict(모델=nm, L1=L[nm][0].mean(), VWAP차이_bp=L[nm][1].mean(),
                         L1_개선pct=(1 - L[nm][0].mean() / L["기준_평균20"][0].mean()) * 100, L1개선_t=t1,
                         VWAP_개선pct=(1 - L[nm][1].mean() / L["기준_평균20"][1].mean()) * 100, VWAP개선_t=t2))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "미국_검증_요약.csv", index=False, encoding="utf-8-sig")
    pd.Series(chk).to_csv(RES / "미국_데이터검사.csv", encoding="utf-8-sig", header=["값"])
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
