# -*- coding: utf-8 -*-
"""보완 2: 예측을 다시 학습하지 않고 쓰는 법을 바꿈 (results/2_성과.csv·2_연도별.csv)
① 문턱 보정: 확률이 늘 0.5 위로 쏠려 있어 '그날까지 지난 252일 예측의 중앙값'보다 높으면 100%(확장 분위, 미래정보 없음)
② 200일선 + LSTM: 둘 다 약세일 때만 현금(200일선의 휩쏘 줄이기) / 둘 중 하나라도 약세면 현금
③ 비용 2배(편도 0.10%) — 보유·200일선·LSTM 이진
④ 기간 분할: 앞 2005~2015 / 뒤 2016~ 샤프·MDD
⑤ 변동성 맞춤(목표 연 12%, 20일 실현 변동성, 최대 100%) — 장부 2장 48번과 비교용
"""
import sys

import numpy as np
import pandas as pd

import rg_lib as G

sys.stdout.reconfigure(encoding="utf-8")
START = pd.Timestamp("2005-01-01")
rows, ys = [], {}


def cagr(r):
    return (1 + r).prod() ** (252 / len(r)) - 1


def seg(ret, a, b):
    x = ret[(ret.index >= a) & (ret.index < b)]
    sh = (x.mean() * 252) / (x.std() * np.sqrt(252))
    mdd = float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())
    return cagr(x), sh, mdd


for name in ["KR", "US"]:
    mk, r, rf, df = G.frame(name)
    pr = pd.read_pickle(G.WORK / f"pred_base_{name}.pkl")
    m = pd.concat([pr.rename("p"), df[["P", "ma200"]]], axis=1)
    m = m[m.index >= START]
    med = pr.rolling(252, min_periods=60).median().shift(1).reindex(m.index)        # 그날 전까지의 예측 중앙값
    up200 = (m["P"] > m["ma200"]).astype(float)
    lstm_up = (m["p"] > 0.5).astype(float)
    lstm_med = (m["p"] > med).astype(float)
    vol20 = r.rolling(20).std().reindex(m.index) * np.sqrt(252)
    sets = [("보유", pd.Series(1.0, index=m.index), G.COST), ("200일선", up200, G.COST),
            ("LSTM 중앙값 문턱", lstm_med, G.COST),
            ("200일선 또는 LSTM 중앙값(둘 다 약세일 때만 현금)", np.maximum(up200, lstm_med), G.COST),
            ("200일선 그리고 LSTM 중앙값(하나라도 약세면 현금)", np.minimum(up200, lstm_med), G.COST),
            ("변동성 맞춤 12%", (0.12 / vol20).clip(upper=1.0), G.COST),
            ("보유 비용 2배", pd.Series(1.0, index=m.index), 2 * G.COST), ("200일선 비용 2배", up200, 2 * G.COST),
            ("LSTM 이진 비용 2배", lstm_up, 2 * G.COST)]
    for lab, w, cost in sets:
        w = pd.Series(w, index=m.index).fillna(method="ffill").fillna(1.0)
        met, ret, res = G.run(mk, r, rf, w, lab, START, cost=cost)
        a = seg(ret, "2005-01-01", "2016-01-01")
        b = seg(ret, "2016-01-01", "2027-01-01")
        met.update({"시장": name, "설정": lab, "평균 비중": float(w.mean()), "비중 바뀐 횟수": len(res["turn"]),
                    "보유 대비 연 초과": cagr(ret) - cagr(r.reindex(ret.index).fillna(0)),
                    "앞 2005~2015 CAGR": a[0], "앞 샤프(무위험 0)": a[1], "앞 MDD": a[2], "뒤 2016~ CAGR": b[0], "뒤 샤프(무위험 0)": b[1], "뒤 MDD": b[2]})
        rows.append(met)
        ys[f"{name} {lab}"] = (1 + ret).groupby(ret.index.year).prod() - 1
        G.p(f"  [{name}] {lab}: CAGR {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} MDD {met['최대낙폭']:.1%} 변동성 {met['변동성']:.1%} | 평균 비중 {w.mean():.2f} 바뀐 {len(res['turn'])} "
            f"| 앞 {a[0]:.1%}/{a[1]:.2f}/{a[2]:.1%} 뒤 {b[0]:.1%}/{b[1]:.2f}/{b[2]:.1%}")
pd.DataFrame(rows).to_csv(G.OUT / "2_성과.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ys).to_csv(G.OUT / "2_연도별.csv", encoding="utf-8-sig")
