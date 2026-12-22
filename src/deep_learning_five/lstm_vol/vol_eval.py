# -*- coding: utf-8 -*-
"""평가: python vol_eval.py <결과 접두사> <예측기들(쉼표)> [시장들] [비용배수들]
예측기: LSTM 태그(work/pred_<태그>) · har · hv5 · hv20 · hv60 (과거 변동성 그대로)
1) 변동성 예측 정확도: 날짜별 '예측 순위 ~ 다음 21일 실현 변동성 순위' 상관(전체·연도별·앞/뒤), 상위 10% 고변동 맞힘률
2) 포트폴리오(월 마지막 표본일, d+1 종가 진입, 비용 뒤):
   저변동30 = 예측 변동성 낮은 30% 동일가중 / 고변동10 제외 = 예측 변동성 상위 10% 뺀 나머지 동일가중 /
   역변동성 = 전 종목을 예측 변동성 수준의 역수로 비중(LSTM·HAR 은 예측 순위를 그날 과거 20일 변동성 분포에 맞춰 수준으로 바꿈)
출력: results/<접두사>_정확도.csv·_전략.csv·_연도별.csv·_데이터검사_포트.csv
"""
import sys

import numpy as np
import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
prefix = sys.argv[1]
preds = sys.argv[2].split(",")
names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["KR", "US"]
cms = tuple(float(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (1.0, 2.0)
C, EC, CB, E = V.C, V.EC, V.CB, V.E
START = pd.Timestamp("2005-01-01")
ACC, ROWS, CHK, YS = [], [], [], {}


def load(pk, name, tg, meta):
    if pk in ("hv5", "hv20", "hv60"):
        pr = meta[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
        pr["pv"] = tg[pk].values
    else:
        pr = pd.read_pickle(V.WORK / f"pred_{pk}_{name}.pkl")
    pr = pr[(pr["d"] >= START) & pr["pv"].notna()].reset_index(drop=True)
    return pr.merge(tg[["d", "code", "fvol", "hv20"]], on=["d", "code"], how="left")


def level(pr):
    """예측 순위 → 그날 과거 20일 변동성 분포의 같은 분위 값(역변동성 비중용 수준)"""
    out = pd.Series(np.nan, index=pr.index)
    for _, ix in pr.groupby("d").groups.items():
        g = pr.loc[ix]
        h = np.sort(g["hv20"].dropna().values)
        if len(h) < 20:
            continue
        r = g["pv"].rank(pct=True).values
        out.loc[ix] = h[np.clip((r * len(h)).astype(int) - 1, 0, len(h) - 1)]
    return out


for name in names:
    mk = EC.mk_of(name)
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    tg = V.targets(mk, meta, name)
    nd = C.next_day_map(mk)
    for pk in preds:
        pr = load(pk, name, tg, meta)
        # 1) 정확도
        ic = pr.groupby("d").apply(lambda g: g["pv"].rank().corr(g["fvol"].rank()) if g["fvol"].notna().sum() > 20 else np.nan).dropna()
        hit = pr.groupby("d").apply(lambda g: ((g["pv"].rank(pct=True) > 0.9) & (g["fvol"].rank(pct=True) > 0.9)).sum() / max(1, (g["pv"].rank(pct=True) > 0.9).sum()))
        row = {"시장": name, "예측기": pk, "변동성 순위 상관": ic.mean(), "앞 2005~2012": ic[ic.index < "2013"].mean(), "뒤 2013~": ic[ic.index >= "2013"].mean(),
               "고변동 상위10% 맞힘률": hit.mean()}
        for y, s in ic.groupby(ic.index.year):
            row[str(y)] = s.mean()
        ACC.append(row)
        V.p(f"  [정확도] {name} {pk}: 순위 상관 {ic.mean():.3f} (앞 {row['앞 2005~2012']:.3f} 뒤 {row['뒤 2013~']:.3f}) 고변동 맞힘 {hit.mean():.1%}")
        # 2) 포트폴리오
        sc = pr.copy()
        sc["p"] = -sc["pv"]
        ew = EC.ew_of(name, sc["d"].min())
        mp = CB.month_points(sc[["d", "code", "p", "pv", "hv20"]].copy())
        if pk in ("hv5", "hv20", "hv60"):
            lv = mp["pv"].values          # 인덱스 정렬 버그 방지(.values)
        else:
            lv = level(mp.reset_index(drop=True)).values
        mp = mp.reset_index(drop=True)
        mp["lv"] = lv
        Wiv = {}
        for d, g in mp.groupby("d"):
            g = g[g["lv"] > 0]
            g = g.assign(lv=g["lv"].clip(lower=g["lv"].quantile(0.05)))   # 변동성 0 근처(거래정지 등) 종목에 비중이 쏠리지 않게 그날 5% 분위 아래는 5% 분위로
            if d in nd and len(g):
                w = 1 / g["lv"].values
                Wiv[nd[d]] = pd.Series(w / w.sum(), index=g["code"].values)
        for cm in cms:
            for lab, kw in [("저변동30", {"q": 0.3}), ("고변동10 제외", {"q": 0.9})]:
                met, res, W, WS = C.evaluate(mk, sc, ew, f"{pk} {lab}", freq="M", target="ret21", cost_mult=cm, **kw)
                met["시장"] = name
                met["포트 변동성"] = float(res["ret"][res["ret"].index >= sc["d"].min()].std() * np.sqrt(252))
                ROWS.append(met)
                if cm == 1.0:
                    CHK.extend(EC.port_check(mk, res, f"{name} {pk} {lab}"))
                    r = res["ret"][res["ret"].index >= sc["d"].min()]
                    YS[f"{name} {pk} {lab}"] = EC.yearly(r)
            met, res = CB.evaluate(mk, Wiv, Wiv, ew, name, f"{pk} 역변동성", cost_mult=cm)   # 매도 쪽 자리에 같은 비중(롱숏 칸은 의미 없음)
            met["포트 변동성"] = float(res["ret"][res["ret"].index >= sc["d"].min()].std() * np.sqrt(252))
            ROWS.append(met)
            if cm == 1.0:
                CHK.extend(EC.port_check(mk, res, f"{name} {pk} 역변동성"))
                YS[f"{name} {pk} 역변동성"] = EC.yearly(res["ret"][res["ret"].index >= sc["d"].min()])
        for r in ROWS[-3 * len(cms):][:3]:
            V.p(f"  [전략] {name} {r['설정']}: CAGR {r['연수익(CAGR)']:.1%} 샤프 {r['샤프']:.2f} MDD {r['최대낙폭']:.1%} 변동성 {r['포트 변동성']:.1%} | "
                f"동일가중 대비 {r['동일가중 대비 알파']:+.1%} (t {r['동일가중 대비 t']:.2f}, 앞 {r['앞 동일가중 대비 t']:.2f} 뒤 {r['뒤 동일가중 대비 t']:.2f}) | 회전율 {r['연 회전율(편도)']:.1f}")
    # 동일가중 기준
    ew = EC.ew_of(name, START)
    r = ew[ew.index >= START]
    ROWS.append({"시장": name, "설정": "동일가중(기준, 샤프는 무위험 0)", "비용배수": 1.0, "연수익(CAGR)": (1 + r).prod() ** (252 / len(r)) - 1,
                 "샤프": float((r.mean() * 252 - 0.0) / (r.std() * np.sqrt(252))), "최대낙폭": float(((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()),
                 "포트 변동성": float(r.std() * np.sqrt(252))})
    YS[f"{name} 동일가중"] = EC.yearly(r)
pd.DataFrame(ACC).to_csv(V.OUT / f"{prefix}_정확도.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ROWS).to_csv(V.OUT / f"{prefix}_전략.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CHK).to_csv(V.OUT / f"{prefix}_데이터검사_포트.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(YS).to_csv(V.OUT / f"{prefix}_연도별.csv", encoding="utf-8-sig")
for c in CHK:
    V.p(f"  [포트 검사] {c['설정']} {c['항목']}: {c['값']}")
