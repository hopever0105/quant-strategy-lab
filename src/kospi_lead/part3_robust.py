# -*- coding: utf-8 -*-
"""3부 반박 검증 — 앞 절반에서 고른 2단계 판(results/part3.json '2단계_앞절반최고')을 의심한다.
① 시차 1개월 더  ② 비용 2배  ③ 10개월선과 겹침  ④ 신호를 무작위 개월만큼 민 위약 500번
⑤ 12개 변형 전체의 뒤 절반 분포(고른 판이 운인가)  ⑥ 단순 역발상(수출 증가율이 그때까지 중앙값보다 낮으면 보유)과 비교
⑦ 연도별·특정 해 빼기. 결과: results/part3_robust.json, part3_yearly.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from signals import END, TEST, TRAIN, backtest, market, metrics, nw, raw, signals  # noqa: E402
import part3_export_forecast as P3  # noqa: E402

RES = HERE / "results"


def r4(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def build_signal(M, F, h, ver, rule):
    y, cur = P3.target(M, h)
    sc = P3.screen(F, y, h)
    sel = sc.index[sc["t"].abs() >= 2.0].tolist()
    cols = sel if ver == "코스피 포함" else [c for c in sel if c != "코스피 1년 수익"]
    p = P3.forecast(F, y, cols, h)
    s = (p > 0) if rule == "예측>0" else (p > cur.reindex(p.index))
    return s.astype(float).where(p.notna()), p, cur


def main():
    M = raw()
    R = market(M)
    J = json.load(open(RES / "part3.json", encoding="utf-8"))
    pick = J["2단계_앞절반최고"]
    h, ver, rule = pick["h"], pick["판"], pick["규칙"]
    F = P3.features(M)
    s, p, cur = build_signal(M, F, h, ver, rule)
    out = dict(고른판=dict(h=h, 판=ver, 규칙=rule))
    r, sw = backtest(s, R, *TEST)
    bh, _ = backtest(pd.Series(1.0, index=R.index), R, *TEST)
    base = metrics(r, R, sw)
    out["기본_뒤절반"] = r4(base)
    out["보유_뒤절반"] = r4(metrics(bh, R))
    # ① 시차 1개월 더: 모든 입력을 1개월 더 늦게 안다고 가정
    F1 = P3.features(M).shift(1)
    s1, _, _ = build_signal(M, F1, h, ver, rule)
    r1, sw1 = backtest(s1, R, *TEST)
    out["①시차1개월더"] = r4(metrics(r1, R, sw1))
    # ② 비용 2배
    r2, sw2 = backtest(s, R, *TEST, cost=0.002)
    out["②비용2배"] = r4(metrics(r2, R, sw2))
    # ③ 10개월선
    j = pd.concat([s, R["ma10"]], axis=1).loc[TEST[0]:TEST[1]].dropna()
    rm, swm = backtest(R["ma10"], R, *TEST)
    cash = R["cash"].reindex(r.index).fillna(0)
    bb, tt = nw((r - cash).values, (rm - cash).values, 3)
    out["③10개월선"] = dict(신호일치율=round(float((j.iloc[:, 0] == j.iloc[:, 1]).mean()), 3), 이동평균=r4(metrics(rm, R, swm)),
                         이동평균대비월알파=round(float(bb[0]), 5), 알파t=round(float(tt[0]), 2), 베타=round(float(bb[1]), 3))
    # ④ 위약: 신호 원형 이동 500번
    rng = np.random.default_rng(11)
    st = s.loc[TEST[0]:TEST[1]]
    sh = []
    for _ in range(500):
        k = int(rng.integers(12, len(st) - 12))
        r_, _ = backtest(pd.Series(np.roll(st.values, k), index=st.index), R, *TEST)
        sh.append(metrics(r_, R)["샤프"])
    out["④위약"] = dict(전략샤프=round(base["샤프"], 3), 위약중앙=round(float(np.median(sh)), 3),
                      위약95퍼=round(float(np.percentile(sh, 95)), 3), 백분위=round(float((np.array(sh) < base["샤프"]).mean() * 100), 1))
    # ⑤ 12개 변형 전체 뒤 절반
    ST = pd.read_csv(RES / "part3_stage2.csv")
    te = ST[ST["구간"] == "뒤 절반"]
    out["⑤변형12개_뒤절반"] = dict(샤프_중앙=round(float(te["샤프"].median()), 3), 샤프_최소=round(float(te["샤프"].min()), 3),
                               샤프_최대=round(float(te["샤프"].max()), 3), 보유샤프보다높은수=int((te["샤프"] > te["보유샤프"]).sum()),
                               고른판_순위=int((te["샤프"] >= base["샤프"] - 1e-9).sum()), 변형수=len(te))
    # ⑥ 단순 역발상: 지금 수출 증가율이 그때까지 중앙값보다 낮으면 보유
    med = cur.expanding(60).median()
    contra = (cur < med).astype(float).where(med.notna())
    rc, swc = backtest(contra, R, *TEST)
    jj = pd.concat([s, contra], axis=1).loc[TEST[0]:TEST[1]].dropna()
    out["⑥단순역발상"] = dict(성과=r4(metrics(rc, R, swc)), 신호일치율=round(float((jj.iloc[:, 0] == jj.iloc[:, 1]).mean()), 3))
    rc_tr, swc_tr = backtest(contra, R, P3.START_FC, TRAIN[1])
    out["⑥단순역발상_앞절반"] = r4(metrics(rc_tr, R, swc_tr))
    # ⑦ 연도별, 특정 해 빼기
    full, _ = backtest(s, R, P3.START_FC, END)
    bhf, _ = backtest(pd.Series(1.0, index=R.index), R, P3.START_FC, END)
    Y = pd.DataFrame({"전략": (1 + full).groupby(full.index.year).prod() - 1,
                      "보유": (1 + bhf).groupby(bhf.index.year).prod() - 1,
                      "보유비중": s.reindex(full.index).shift(1).fillna(1).groupby(full.index.year).mean()})
    Y.to_csv(RES / "part3_yearly.csv", encoding="utf-8-sig")
    yt = Y.loc[2014:]
    out["⑦뒤절반_이긴해"] = f"{int((yt['전략'] > yt['보유']).sum())}/{len(yt)}"
    for ex in ([2022], [2026], [2022, 2026], [2018]):
        rr = r[~r.index.year.isin(ex)]
        bb_ = bh[~bh.index.year.isin(ex)]
        out[f"⑦{'·'.join(map(str, ex))}제외"] = dict(전략=r4(metrics(rr, R)), 보유=r4(metrics(bb_, R)))
    # 1단계 정확도와 2단계 성과의 관계: 고른 판의 예측 정확도
    yv, _ = P3.target(M, h)
    out["고른판_1단계정확도_뒤절반"] = r4(P3.oos(p, yv, cur, *TEST))
    s.to_pickle(RES / "part3_pick_signal.pkl")
    pd.DataFrame({"전략": full, "보유": bhf}).to_pickle(RES / "part3_pick_series.pkl")
    json.dump(out, open(RES / "part3_robust.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(Y.round(3).to_string())


if __name__ == "__main__":
    main()
