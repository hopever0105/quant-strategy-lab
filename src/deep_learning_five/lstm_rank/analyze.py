# -*- coding: utf-8 -*-
"""회차 분석: python analyze.py <결과 접두사> <예측 태그> [비교 태그(쉼표, 선택)]
1) 연도별 IC(다음 21일)·국면별 IC(지수 200일선 위/아래)·앞(2005~2012)/뒤(2013~) IC
2) 신경망이 본 것: 월말 표본일마다 예측 순위를 격자 225칸(백분위)에 회귀(Fama-MacBeth) → 지표 × 날짜 평균 계수·t [_격자계수.csv]
   + 마지막 날 지표 15개만으로 회귀한 계수·평균 R² [_대리계수.csv]
3) 요인 회귀(한국: 시장·규모·모멘텀·1개월 반전·저변동, 미국: FF6 + 1개월 반전 + 저변동) — 하위10 제외·상위10+버퍼 매수(비용 뒤), 롱숏(비용 전)
4) 쏠림: 월말 상위 10% − 유니버스 다음 21일 초과(비용 전), 그 안 수익 상위 5% 종목-달을 양쪽에서 뺀 뒤 값
5) 비교 태그와 예측 순위 상관
출력: results/<접두사>_*.csv
"""
import sys

import numpy as np
import pandas as pd

import ls_lib as I

sys.stdout.reconfigure(encoding="utf-8")
prefix, tag = sys.argv[1], sys.argv[2]
comp = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []
names = sys.argv[4].split(",") if len(sys.argv) > 4 else ["KR", "US"]
C, EC, CB = I.C, I.EC, I.CB
START = pd.Timestamp("2005-01-01")
IC_ROWS, GRID_ROWS, SUR_ROWS, FAC_ROWS, CUT_ROWS, CMP_ROWS = [], [], [], [], [], []


def load(tg, name):
    if tg == "lowvol":
        m = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
        pr = m[["d", "code", "ret", "ret21", "rk", "y", "y21"]].copy()
        pr["p"] = -m["vol20"]
    elif tg == "cc21":
        pr = pd.read_pickle(C.WORK / f"pred_r1_y21_{name}.pkl")
    else:
        fn = I.WORK / f"pred_{tg}_{name}.pkl"
        pr = pd.read_pickle(fn if fn.exists() else I.IG_WORK / f"pred_{tg}_{name}.pkl")
    return pr[(pr["d"] >= START) & pr["p"].notna()].reset_index(drop=True)


def ict(s):
    s = s.dropna()
    return s.mean(), s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan


for name in names:
    mk = EC.mk_of(name)
    meta = pd.read_pickle(C.WORK / f"meta_{name}_20.pkl")
    G = I.grids(mk, meta, name)
    pr = load(tag, name)
    key = meta[["d", "code"]].reset_index().rename(columns={"index": "gi"})
    pr = pr.merge(key, on=["d", "code"], how="left")
    # 1) IC
    ic = C.ic_series(pr, "p", "ret21")
    m_, t_ = ict(ic)
    IC_ROWS.append({"시장": name, "구분": "전체", "IC": m_, "t(겹침 있음)": t_})
    for y, s in ic.groupby(ic.index.year):
        IC_ROWS.append({"시장": name, "구분": f"{y}", "IC": s.mean(), "t(겹침 있음)": ict(s)[1]})
    for lab, s in [("앞 2005~2012", ic[ic.index < "2013-01-01"]), ("뒤 2013~", ic[ic.index >= "2013-01-01"])]:
        a, b = ict(s)
        IC_ROWS.append({"시장": name, "구분": lab, "IC": a, "t(겹침 있음)": b})
    px = (1 + mk["bench"].fillna(0)).cumprod()
    up = (px > px.rolling(200, min_periods=150).mean()).reindex(ic.index)
    for lab, s in [("지수 200일선 위", ic[up.fillna(False).values]), ("지수 200일선 아래", ic[~up.fillna(True).values])]:
        a, b = ict(s)
        IC_ROWS.append({"시장": name, "구분": lab, "IC": a, "t(겹침 있음)": b})
    I.p(f"  [IC] {name} {tag}: 전체 {m_:.4f} (t {t_:.1f}) | " + " ".join(f"{r['구분']} {r['IC']:.3f}" for r in IC_ROWS if r["시장"] == name and r["구분"][:2] in ("앞 ", "뒤 ", "지수")))
    I.p("  [연도별 IC] " + name + " " + ", ".join(f"{r['구분']} {r['IC']:.3f}" for r in IC_ROWS if r["시장"] == name and r["구분"].isdigit()))

    # 2) 격자 회귀(월말 표본일)
    mp = CB.month_points(pr[["d", "code", "p", "gi", "ret21"]].copy())
    coefs, coefs15, r2s = [], [], []
    for d, g in mp.groupby("d"):
        if len(g) < 100:
            continue
        x = np.asarray(G[np.sort(g["gi"].values.astype(int))], dtype=np.float64)
        g = g.sort_values("gi")
        yv = g["p"].rank(pct=True).values - 0.5
        X225 = np.c_[np.ones(len(g)), x.reshape(len(g), -1) - 0.5]
        b, *_ = np.linalg.lstsq(X225, yv, rcond=None)
        coefs.append(b[1:])
        X15 = np.c_[np.ones(len(g)), x[:, :, -1] - 0.5]
        b15, *_ = np.linalg.lstsq(X15, yv, rcond=None)
        coefs15.append(b15[1:])
        r2s.append(1 - np.var(yv - X15 @ b15) / np.var(yv))
    cf = np.array(coefs)
    mean, tt = cf.mean(0), cf.mean(0) / cf.std(0) * np.sqrt(len(cf))
    for k, nm in enumerate(I.IND):
        for j in range(I.NDAY):
            GRID_ROWS.append({"시장": name, "지표": nm, "지표(한글)": I.IND_KO[k], "날짜": f"d-{I.NDAY - 1 - j}" if j < I.NDAY - 1 else "d",
                              "계수": mean[k * I.NDAY + j], "t": tt[k * I.NDAY + j]})
    c15 = np.array(coefs15)
    m15, t15 = c15.mean(0), c15.mean(0) / c15.std(0) * np.sqrt(len(c15))
    for k, nm in enumerate(I.IND):
        SUR_ROWS.append({"시장": name, "지표": nm, "지표(한글)": I.IND_KO[k], "계수(마지막 날)": m15[k], "t": t15[k]})
    SUR_ROWS.append({"시장": name, "지표": "평균 R2", "지표(한글)": "마지막 날 15개로 예측 순위 설명력", "계수(마지막 날)": float(np.mean(r2s)), "t": np.nan})
    order = np.argsort(-np.abs(t15))
    I.p(f"  [대리] {name}: 마지막 날 15개 평균 R² {np.mean(r2s):.2f} | " + ", ".join(f"{I.IND[k]} {m15[k]:+.2f}(t {t15[k]:.0f})" for k in order[:8]))
    # 지표별 '날짜 합' 계수(시간 축 전체)와 앞쪽 14일 합(경로가 주는 몫)
    for k, nm in enumerate(I.IND):
        seg = cf[:, k * I.NDAY:(k + 1) * I.NDAY]
        s_all = seg.sum(1)
        s_past = seg[:, :-1].sum(1)
        SUR_ROWS.append({"시장": name, "지표": nm + " 15일 합", "지표(한글)": I.IND_KO[k] + " (225칸 회귀, 15일 합)", "계수(마지막 날)": s_all.mean(),
                         "t": s_all.mean() / s_all.std() * np.sqrt(len(s_all))})
        SUR_ROWS.append({"시장": name, "지표": nm + " 앞 14일 합", "지표(한글)": I.IND_KO[k] + " (225칸 회귀, d 제외 14일 합)", "계수(마지막 날)": s_past.mean(),
                         "t": s_past.mean() / s_past.std() * np.sqrt(len(s_past))})

    # 3) 요인 회귀
    f, fcols = CB.factors(mk)
    for lab, kw in [("하위10 제외", {"q": 0.9, "freq": "M", "target": "ret21"}), ("상위10+버퍼", {"q": 0.1, "buffer": 0.3, "freq": "M", "target": "ret21"})]:
        met, res, W, WS = C.evaluate(mk, pr, EC.ew_of(name, pr["d"].min()), lab, **kw)
        r = res["ret"][res["ret"].index >= pr["d"].min()]
        row = CB.freg(r, f, fcols)
        FAC_ROWS.append({"시장": name, "설정": f"{tag} {lab}", "대상": "매수(비용 뒤)", **row})
        if lab == "상위10+버퍼":
            Rr = mk["R"].astype("float64").fillna(0.0)
            W2, WS2 = C.weights(pr, q=0.1, freq="M", nd=C.next_day_map(mk))
            resl = C.E.backtest(Rr, mk["rf"], W2, cost=0.0, end=mk["U"].index[-1])
            resb = C.E.backtest(Rr, mk["rf"], WS2, cost=0.0, end=mk["U"].index[-1])
            ls = (resl["ret"] - resb["ret"].reindex(resl["ret"].index).fillna(0))
            ls = ls[ls.index >= pr["d"].min()]
            row2 = CB.freg(ls, f, fcols, excess=False)
            FAC_ROWS.append({"시장": name, "설정": f"{tag} 상위10 − 하위10", "대상": "롱숏(비용 전)", **row2})
            I.p(f"  [요인] {name} 롱숏: 알파 {row2['알파(연)']:+.1%} (t {row2['알파t']:.2f}) " + " ".join(f"{c} {row2[c]:+.2f}({row2[c + '_t']:.1f})" for c in fcols))
        I.p(f"  [요인] {name} {lab} 매수: 알파 {row['알파(연)']:+.1%} (t {row['알파t']:.2f}) " + " ".join(f"{c} {row[c]:+.2f}({row[c + '_t']:.1f})" for c in fcols))

    # 4) 쏠림(비용 전, 표본 단위)
    x = mp.dropna(subset=["ret21"]).copy()
    x["top"] = x.groupby("d")["p"].rank(pct=True) > 0.9
    x["big"] = x.groupby("d")["ret21"].rank(pct=True) > 0.95
    a = x.groupby("d").apply(lambda g: g.loc[g["top"], "ret21"].mean() - g["ret21"].mean())
    b_ = x.groupby("d").apply(lambda g: g.loc[g["top"] & ~g["big"], "ret21"].mean() - g.loc[~g["big"], "ret21"].mean())
    for lab, s in [("상위 10% − 유니버스(다음 21일, 월)", a), ("양쪽에서 수익 상위 5% 종목-달 뺀 뒤", b_)]:
        m1, t1 = ict(s)
        CUT_ROWS.append({"시장": name, "구분": lab, "월 평균": m1, "t": t1})
    I.p(f"  [쏠림] {name}: 상위 10% 초과 월 {a.mean():+.2%} (t {ict(a)[1]:.2f}) → 상위 5% 뺀 뒤 {b_.mean():+.2%} (t {ict(b_)[1]:.2f})")

    # 5) 비교 태그와 순위 상관
    for ct in comp:
        try:
            q = load(ct, name)[["d", "code", "p"]].rename(columns={"p": "q"})
        except FileNotFoundError:
            continue
        mm = CB.month_points(pr[["d", "code", "p"]].copy()).merge(q, on=["d", "code"])
        rc = mm.groupby("d").apply(lambda g: g["p"].rank().corr(g["q"].rank()))
        CMP_ROWS.append({"시장": name, "비교": ct, "월말 예측 순위 상관 평균": rc.mean(), "최소": rc.min()})
        I.p(f"  [비교] {name} {tag} vs {ct}: 순위 상관 {rc.mean():.2f}")

pd.DataFrame(IC_ROWS).to_csv(I.OUT / f"{prefix}_IC.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(GRID_ROWS).to_csv(I.OUT / f"{prefix}_격자계수.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(SUR_ROWS).to_csv(I.OUT / f"{prefix}_대리계수.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(FAC_ROWS).to_csv(I.OUT / f"{prefix}_요인회귀.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CUT_ROWS).to_csv(I.OUT / f"{prefix}_상위5퍼_제거.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CMP_ROWS).to_csv(I.OUT / f"{prefix}_순위상관.csv", index=False, encoding="utf-8-sig")
