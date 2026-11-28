# -*- coding: utf-8 -*-
"""이익 가속도 전략 — 5) 사건 분석: 주가 꼭대기·바닥은 이익 정점·바닥보다 몇 달 앞섰나.

정점(분기 q*): TTM 영업이익이 앞뒤 4분기 중 최대, 흑자, 이후 4분기 안에 30% 이상 감소.
증가 폭 정점: q* 이전 8분기(q* 포함) 중 g가 최대인 분기.
바닥: TTM 영업이익률이 앞뒤 4분기 중 최소, 이후 4분기 안에 5%p 이상 회복.
주가 꼭대기(바닥): 분기말 기준 −24 ~ +12개월 월말 종가의 최대(최소). 경기순환주(그 시점 cyc 상위 1/3)만.
실전 확인: '감속이 처음 공시된 날'(증가 폭 정점 다음 분기 공시일) 시점에 이미 꼭대기 대비 얼마 빠졌나, 이후 12개월 초과수익.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from backtest import Market  # noqa: E402

DATA, RES = HERE / "data", HERE / "results"


def months_between(a, b):
    return (a.year - b.year) * 12 + (a.month - b.month)


def find(mk):
    M = Market(mk)
    QM = pd.read_pickle(DATA / f"{mk}_qm.pkl")
    me = M.me
    cyc_thr = M.panel.groupby("t")["cyc"].quantile(2 / 3)
    ew = M.panel.groupby("t")["code"].apply(list)
    fwd = me.shift(-12) / me - 1
    ew_fwd = pd.Series({t: fwd.loc[t, [c for c in names if c in fwd.columns]].mean() for t, names in ew.items() if t in fwd.index})
    ev = []
    for code, g in QM.groupby("code"):
        if code not in me.columns:
            continue
        g = g.reset_index(drop=True)
        p = me[code].dropna()
        if len(p) < 36:
            continue
        op, mg = g["op_ttm"].values, g["margin_ttm"].values
        for i in range(4, len(g) - 4):
            q = g.loc[i, "qend"]
            if not np.isfinite(op[i - 4:i + 5]).all():
                continue
            thr = cyc_thr[cyc_thr.index <= q]
            if not len(thr) or not np.isfinite(g.loc[i, "cyc"]) or g.loc[i, "cyc"] < thr.iloc[-1]:
                continue
            w = p[(p.index >= q - pd.DateOffset(months=24)) & (p.index <= q + pd.DateOffset(months=12))]
            if len(w) < 30:
                continue
            # 정점
            if op[i] > 0 and op[i] == np.nanmax(op[i - 4:i + 5]) and np.nanmin(op[i + 1:i + 5]) <= 0.7 * op[i]:
                gi = g.loc[max(0, i - 7):i, "g"]
                if gi.notna().any():
                    j = gi.idxmax()
                    pk = w.idxmax()
                    sell_q = j + 1
                    s_day = g.loc[sell_q, "avail"] if sell_q < len(g) else pd.NaT
                    s_t = me.index[me.index <= s_day][-1] if pd.notna(s_day) and (me.index <= s_day).any() else None
                    e_t = me.index[me.index <= g.loc[i, "avail"]][-1] if (me.index <= g.loc[i, "avail"]).any() else None
                    row = dict(시장=mk, 종류="정점", code=code, 이익정점분기=q.date(), 증가폭정점분기=g.loc[j, "qend"].date(),
                               주가꼭대기=pk.date(), 이익정점앞선개월=months_between(q, pk),
                               증가폭정점앞선개월=months_between(g.loc[j, "qend"], pk),
                               정점이익_조=op[i] / (1e12 if mk == "kr" else 1e9))
                    for nm, t in [("감속공시", s_t), ("정점공시", e_t)]:
                        if t is not None and t in p.index:
                            row[f"{nm}때꼭대기대비"] = p.loc[t] / w.max() - 1
                            f = fwd.loc[t, code] if t in fwd.index else np.nan
                            row[f"{nm}후12개월초과"] = f - ew_fwd.get(t, np.nan) if np.isfinite(f) else np.nan
                    ev.append(row)
            # 바닥
            if np.isfinite(mg[i - 4:i + 5]).all() and mg[i] == np.min(mg[i - 4:i + 5]) and np.max(mg[i + 1:i + 5]) - mg[i] >= 0.05:
                tr = w.idxmin()
                e_t = me.index[me.index <= g.loc[i, "avail"]][-1] if (me.index <= g.loc[i, "avail"]).any() else None
                row = dict(시장=mk, 종류="바닥", code=code, 이익정점분기=q.date(), 주가꼭대기=tr.date(),
                           이익정점앞선개월=months_between(q, tr))
                if e_t is not None and e_t in p.index:
                    row["정점공시때꼭대기대비"] = p.loc[e_t] / w.min() - 1     # 바닥 공시 때 이미 바닥 대비 오른 폭
                    f = fwd.loc[e_t, code] if e_t in fwd.index else np.nan
                    row["정점공시후12개월초과"] = f - ew_fwd.get(e_t, np.nan) if np.isfinite(f) else np.nan
                ev.append(row)
    return pd.DataFrame(ev)


def summarize(E):
    out = {}
    for (mk, kind), g in E.groupby(["시장", "종류"]):
        d = dict(건수=len(g), 종목수=int(g["code"].nunique()),
                 이익보다주가가앞선개월_중앙값=float(g["이익정점앞선개월"].median()),
                 이익보다주가가앞선개월_평균=round(float(g["이익정점앞선개월"].mean()), 1),
                 주가가먼저인비율=round(float((g["이익정점앞선개월"] > 0).mean()), 3))
        if kind == "정점":
            d.update(증가폭정점보다주가가앞선개월_중앙값=float(g["증가폭정점앞선개월"].median()),
                     증가폭정점보다주가가먼저인비율=round(float((g["증가폭정점앞선개월"] > 0).mean()), 3),
                     감속공시때_꼭대기대비_중앙값=round(float(g["감속공시때꼭대기대비"].median()), 3),
                     감속공시후12개월초과_평균=round(float(g["감속공시후12개월초과"].mean()), 3),
                     감속공시후12개월초과_중앙값=round(float(g["감속공시후12개월초과"].median()), 3),
                     정점공시때_꼭대기대비_중앙값=round(float(g["정점공시때꼭대기대비"].median()), 3),
                     정점공시후12개월초과_평균=round(float(g["정점공시후12개월초과"].mean()), 3))
        else:
            d.update(바닥공시때_바닥대비_중앙값=round(float(g["정점공시때꼭대기대비"].median()), 3),
                     바닥공시후12개월초과_평균=round(float(g["정점공시후12개월초과"].mean()), 3),
                     바닥공시후12개월초과_중앙값=round(float(g["정점공시후12개월초과"].median()), 3))
        out[f"{mk}_{kind}"] = d
    return out


if __name__ == "__main__":
    E = pd.concat([find("kr"), find("us")], ignore_index=True)
    E.to_csv(RES / "events.csv", index=False, encoding="utf-8-sig")
    S = summarize(E)
    json.dump(S, open(RES / "events_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(S, ensure_ascii=False, indent=1))
    for c in ["000660", "005930", "MU"]:
        print(E[(E["code"] == c)].to_string())
