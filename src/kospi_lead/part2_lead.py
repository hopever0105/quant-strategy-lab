# -*- coding: utf-8 -*-
"""2부. 코스피보다 먼저 움직이는 지표 → 코스피 비중 전략. 앞 절반에서 고르고 뒤 절반에서 검증(고치지 않음).
결과: results/part2_*.csv, part2.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from signals import CAND, END, TEST, TRAIN, backtest, market, metrics, nw, raw, signals  # noqa: E402

RES = HERE / "results"
T_MIN = 2.0


def r4(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def pred_stats(s, R, a, b):
    """신호>0 이면 1. 다음 달 초과수익 ~ 1[신호>0] 의 NW t, 연속값 순위상관(다음 3개월)."""
    ex = (R["eq"] - R["cash"]).shift(-1)
    ex3 = (R["eq"] - R["cash"]).rolling(3).sum().shift(-3)
    j = pd.concat([s.rename("s"), ex.rename("y"), ex3.rename("y3")], axis=1).loc[a:b].dropna()
    if len(j) < 36 or j["s"].gt(0).nunique() < 2:
        return dict(t=np.nan, 차이=np.nan, IC3=np.nan, 보유비율=np.nan, 표본=len(j))
    x = (j["s"] > 0).astype(float).values
    bb, tt = nw(j["y"].values, x, 3)
    ic = j["s"].rank().corr(j["y3"].rank())
    return dict(t=tt[1], 차이=bb[1] * 12, IC3=ic, 보유비율=x.mean(), 표본=len(j))


def leadlag(S, k12):
    out = {}
    for nm in S.columns:
        x = S[nm]
        r = pd.Series({L: k12.corr(x.shift(L)) for L in range(-12, 13)})   # +L: 지표가 L개월 먼저
        if r.notna().sum() < 10:
            continue
        out[nm] = dict(최적간격=int(r.idxmax()), 최고상관=round(r.max(), 3), 같은달=round(r[0], 3),
                       지표6개월먼저=round(r[6], 3), 지표3개월먼저=round(r[3], 3))
    return pd.DataFrame(out).T


def composite(S, names, min_obs=36):
    z = pd.DataFrame({n: S[n] / S[n].expanding(min_obs).std() for n in names})
    return z.mean(axis=1, skipna=True).where(z.notna().sum(axis=1) > 0)


def main():
    M = raw()
    R = market(M)
    S = signals(M=M)
    k12 = np.log(M["코스피"]).diff(12)
    LL = leadlag(S, k12)
    rows = []
    for nm in S.columns:
        a = pred_stats(S[nm], R, *TRAIN)
        b = pred_stats(S[nm], R, *TEST)
        rows.append(dict(지표=nm, 분류=CAND[nm][4], 앞절반_t=a["t"], 앞절반_연차이=a["차이"], 앞절반_IC3=a["IC3"],
                         앞절반_보유비율=a["보유비율"], 앞절반_표본=a["표본"],
                         뒤절반_t=b["t"], 뒤절반_연차이=b["차이"], 뒤절반_IC3=b["IC3"], 뒤절반_표본=b["표본"]))
    P = pd.DataFrame(rows).set_index("지표")
    P = P.join(LL)
    # 보유·현금 각 상태가 앞 절반에 24개월 이상이어야 t값이 의미 있음(검토 중 추가: 거의 늘 보유인 신호가 t 27로 뽑힌 문제)
    P["앞절반_보유월"] = (P["앞절반_보유비율"] * P["앞절반_표본"]).round()
    P["상태충분"] = (P["앞절반_보유월"] >= 24) & ((P["앞절반_표본"] - P["앞절반_보유월"]) >= 24)
    P["선택"] = (P["앞절반_t"] >= T_MIN) & P["상태충분"]
    if not P["선택"].any():
        # 미리 정한 기준을 통과한 지표가 없으면: 참고용으로 앞 절반 t 상위 3개(상태 충분한 것) 합성 — '완화판'으로 따로 표기
        top = P[P["상태충분"]].sort_values("앞절반_t", ascending=False).head(3).index
        P.loc[top, "완화판"] = True
    P.sort_values("앞절반_t", ascending=False).to_csv(RES / "part2_candidates.csv", encoding="utf-8-sig")
    sel = P.index[P["선택"]].tolist()
    relaxed = False
    if not sel:
        sel = P.index[P.get("완화판", pd.Series(False, index=P.index)).fillna(False).astype(bool)].tolist()
        relaxed = True
    print(P[["앞절반_t", "뒤절반_t", "앞절반_보유월", "최적간격", "최고상관", "선택"]].sort_values("앞절반_t", ascending=False).round(2).to_string())
    print("선택", sel)

    # 백테스트
    bt_rows, series = [], {}
    bh = pd.Series(1.0, index=R.index)
    strategies = {"매수 후 보유": bh, "10개월 이동평균": R["ma10"]}
    for nm in sel:
        strategies[f"지표: {nm}"] = (S[nm] > 0).astype(float).where(S[nm].notna())
    comp = composite(S, sel) if sel else None
    if comp is not None:
        strategies["합성(고른 지표 평균)"] = (comp > 0).astype(float).where(comp.notna())
        strategies["합성 그리고 10개월선"] = ((comp > 0) & (R["ma10"] > 0)).astype(float).where(comp.notna())
        strategies["합성 또는 10개월선"] = ((comp > 0) | (R["ma10"] > 0)).astype(float).where(comp.notna())
    for nm, s in strategies.items():
        for seg, (a, b) in [("앞 절반", TRAIN), ("뒤 절반", TEST), ("전체", (TRAIN[0], END))]:
            r, sw = backtest(s, R, a, b)
            series[(nm, seg)] = r
            m = metrics(r, R, sw)
            bh_r = series.get(("매수 후 보유", seg))
            if bh_r is not None and nm != "매수 후 보유":
                bb, tt = nw(r.values - R["cash"].reindex(r.index).fillna(0).values,
                            bh_r.values - R["cash"].reindex(bh_r.index).fillna(0).values, 3)
                m.update(보유대비월알파=bb[0], 알파t=tt[0], 베타=bb[1])
            bt_rows.append(dict(전략=nm, 구간=seg, **r4(m)))
    BT = pd.DataFrame(bt_rows)
    BT.to_csv(RES / "part2_backtest.csv", index=False, encoding="utf-8-sig")
    print(BT[BT["구간"] != "전체"].round(3).to_string())
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in series.items()}).to_pickle(RES / "part2_series.pkl")

    # 연도별(뒤 절반)
    yr = {}
    for nm in strategies:
        r = series[(nm, "전체")]
        yr[nm] = (1 + r).groupby(r.index.year).prod() - 1
    pd.DataFrame(yr).to_csv(RES / "part2_yearly.csv", encoding="utf-8-sig")

    out = dict(선택=sel, 완화판=relaxed, 기준통과=P.index[P["선택"]].tolist(), 후보수=len(CAND), 본페로니_t=3.13, 본페로니통과_앞절반=P.index[P["앞절반_t"] >= 3.13].tolist())
    # 반박 1: 발표 시차 1개월 더
    S2 = signals(extra_lag=1, M=M)
    r1 = {}
    for nm in sel:
        r, sw = backtest((S2[nm] > 0).astype(float).where(S2[nm].notna()), R, *TEST)
        r1[nm] = r4(metrics(r, R, sw))
    if sel:
        c2 = composite(S2, sel)
        r, sw = backtest((c2 > 0).astype(float).where(c2.notna()), R, *TEST)
        r1["합성"] = r4(metrics(r, R, sw))
    out["반박1_시차1개월더_뒤절반"] = r1
    # 반박 2: 10개월선과 겹침
    if comp is not None:
        cs = (comp > 0).astype(float).where(comp.notna())
        j = pd.concat([cs, R["ma10"]], axis=1).loc[TEST[0]:TEST[1]].dropna()
        agree = float((j.iloc[:, 0] == j.iloc[:, 1]).mean())
        rc, ra = series[("합성(고른 지표 평균)", "뒤 절반")], series[("10개월 이동평균", "뒤 절반")]
        cash = R["cash"].reindex(rc.index).fillna(0)
        bb, tt = nw((rc - cash).values, (ra - cash).values, 3)
        out["반박2_10개월선"] = dict(신호일치율_뒤절반=round(agree, 3), 이동평균대비월알파=round(float(bb[0]), 5), 알파t=round(float(tt[0]), 2),
                                 베타=round(float(bb[1]), 3))
        # 반박 3: 신호를 무작위 개월만큼 밀기(원형) 500번 — 뒤 절반 샤프 백분위
        rng = np.random.default_rng(7)
        base = metrics(rc, R)["샤프"]
        cst = cs.loc[TEST[0]:TEST[1]]
        sh = []
        for _ in range(500):
            kk = int(rng.integers(12, len(cst) - 12))
            ps = pd.Series(np.roll(cst.values, kk), index=cst.index)
            r, _ = backtest(ps, R, *TEST)
            sh.append(metrics(r, R)["샤프"])
        out["반박3_위약"] = dict(전략샤프=round(base, 3), 위약중앙=round(float(np.median(sh)), 3),
                              백분위=round(float((np.array(sh) < base).mean() * 100), 1), 보유샤프=round(metrics(series[("매수 후 보유", "뒤 절반")], R)["샤프"], 3))
    # 데이터 검사
    eq = R["eq"].loc[TRAIN[0]:END]
    out["데이터검사"] = dict(코스피월수익_상위5={str(k.date()): round(v, 4) for k, v in eq.nlargest(5).items()},
                         코스피월수익_하위5={str(k.date()): round(v, 4) for k, v in eq.nsmallest(5).items()},
                         월30퍼초과=int((eq.abs() > 0.3).sum()),
                         변동성배수_합성=round(float(series[("합성(고른 지표 평균)", "전체")].std() / eq.std()), 2) if comp is not None else None,
                         신호시작={nm: str(S[nm].first_valid_index().date()) for nm in sel})
    json.dump(out, open(RES / "part2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
