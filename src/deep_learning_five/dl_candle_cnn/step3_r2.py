# -*- coding: utf-8 -*-
"""보완 2회차: 신경망이 본 것 풀기 + 단순 규칙과 합치기 + 수익 원천 분해
python step3_r2.py <예측 태그>   (예: base → work/pred_base_<시장>.pkl, r1_y21 → work/pred_r1_y21_<시장>.pkl)
1) 그림 특징 13개(창 안 종가 위치·당일 종가 위치·윗꼬리·아랫꼬리·몸통·5일/20일 그림 기울기·이동평균 대비·
   마지막 날/5일/20일 거래대금 막대·최근 5일 봉 길이·고점 이후 경과일) + 실제 단위 특징 4개(r5·r20·vol20·vsurge)로
   CNN 확률 순위를 날짜별 회귀(Fama-MacBeth) → 평균 계수·t·평균 R²  [results/3_대리모형_계수.csv]
2) 대리 모형 점수(그해 1월 1일 전 날짜의 평균 계수만 사용 = 표본 밖) → IC·전략. BRAIN 수식 후보의 근거.
3) CNN + 20일 저변동 순위 합 / 저변동 단독 → 하위 10% 제외(주간·월간), 상위 10% 월간
4) 요인 회귀(한국: 시장·규모·모멘텀·1개월 반전·저변동, 미국: FF6 + 1개월 반전 + 저변동) — 주요 설정
5) 국면별 IC(지수 200일선 위/아래), 연도별 IC, 유니버스 시가총액 상·하위 절반(거래대금 기준 대용) IC
6) 상위 10% 월간에서 그 달 수익 상위 5% 종목-달 빼고 남는 초과(표본 단위, 비용 전)
출력: results/3_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import cc_lib as C
import eval_common as EC

sys.stdout.reconfigure(encoding="utf-8")
TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
t0 = time.time()
CB = C.CB
PF = ["f_cl20", "f_cl1", "f_uwick", "f_lwick", "f_body", "f_sl5", "f_sl20", "f_ma", "f_v1", "f_v5", "f_v20", "f_rng5", "f_since_hi"]
RF_ = ["r5", "r20", "vol20", "vsurge"]
ALLF = PF + RF_


def pic_feats(name, pr):
    """예측 표본(d, code)에 그림 특징 붙이기 (X 는 o,h,l,c,ma,vol 0~1)"""
    meta, X = C.samples(EC.mk_of(name))
    key = meta[["d", "code"]].reset_index().rename(columns={"index": "ix"})
    pr = pr.merge(key, on=["d", "code"], how="left")
    ix = pr["ix"].values.astype(int)
    xs = np.asarray(X[ix], dtype=np.float32)            # n × 6 × 20
    o, h, l_, c, ma, v = (xs[:, k, :] for k in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        cl = np.where(np.isfinite(c), c, np.nan)
        cf = pd.DataFrame(cl.T).ffill().values.T         # 거래 없는 날은 앞 값
        hl = h[:, -1] - l_[:, -1]
        f = {
            "f_cl20": cf[:, -1],
            "f_cl1": np.where(hl > 0, (c[:, -1] - l_[:, -1]) / hl, 0.5),
            "f_uwick": h[:, -1] - np.fmax(o[:, -1], c[:, -1]),
            "f_lwick": np.fmin(o[:, -1], c[:, -1]) - l_[:, -1],
            "f_body": c[:, -1] - o[:, -1],
            "f_sl5": cf[:, -1] - cf[:, -6],
            "f_sl20": cf[:, -1] - cf[:, 0],
            "f_ma": cf[:, -1] - ma[:, -1],
            "f_v1": np.nan_to_num(v[:, -1], nan=0.0),
            "f_v5": np.nanmean(v[:, -5:], 1),
            "f_v20": np.nanmean(v, 1),
            "f_rng5": np.nanmean(h[:, -5:] - l_[:, -5:], 1),
            "f_since_hi": (19 - np.nanargmax(np.where(np.isfinite(h), h, -1), 1)) / 19.0,
        }
    for k, val in f.items():
        pr[k] = val
    return pr.drop(columns="ix")


def ranks(g, cols):
    return np.column_stack([g[c].rank(pct=True).fillna(0.5).values - 0.5 for c in cols])


def fama_macbeth(pr, cols, ycol="p"):
    rows = []
    for d, g in pr.groupby("d"):
        g = g[g[ycol].notna()]
        if len(g) < 100:
            continue
        y = g[ycol].rank(pct=True).values - 0.5
        Xf = np.column_stack([ranks(g, cols), np.ones(len(g))])
        b, *_ = np.linalg.lstsq(Xf, y, rcond=None)
        fit = Xf @ b
        r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(dict(zip(cols, b[:-1]), d=d, R2=r2))
    return pd.DataFrame(rows).set_index("d")


def surrogate_score(pr, coefs, cols):
    """그해 1월 1일 전 날짜의 평균 계수로 점수(표본 밖)"""
    out = pd.Series(np.nan, index=pr.index)
    years = sorted(pr["d"].dt.year.unique())
    for y in years:
        past = coefs[coefs.index < pd.Timestamp(f"{y}-01-01")]
        if len(past) < 52:
            continue
        b = past[cols].mean().values
        m = pr["d"].dt.year == y
        for d, g in pr[m].groupby("d"):
            out.loc[g.index] = ranks(g, cols) @ b
    return out


def with_score(pr, s):
    b = pr.copy()
    b["p"] = s
    return b[b["p"].notna()].reset_index(drop=True)


def rk(pr, col, sgn=1):
    return (sgn * pr[col]).groupby(pr["d"]).rank(pct=True)


def ic_t(ic):
    ic = ic.dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), len(ic)


items, fm_rows, ic_rows, fac_rows, cut_rows = [], [], [], [], []
H = {}
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    pr = pd.read_pickle(C.WORK / f"pred_{TAG}_{name}.pkl")
    pr = EC.with_simple(name, pr)
    pr = pic_feats(name, pr)
    tgt = "ret21" if "y21" in TAG else "ret"
    H[name] = pr
    # 1) 대리 모형
    fm = fama_macbeth(pr, ALLF)
    for c in ALLF:
        s = fm[c]
        fm_rows.append({"시장": name, "특징": c, "평균 계수": s.mean(), "t": s.mean() / s.std() * np.sqrt(len(s)),
                        "앞(~2012) 평균": s[s.index < "2013-01-01"].mean(), "뒤(2013~) 평균": s[s.index >= "2013-01-01"].mean()})
    fm_rows.append({"시장": name, "특징": "평균 R2", "평균 계수": fm["R2"].mean()})
    C.p(f"  [대리] {name} 평균 R2 {fm['R2'].mean():.3f}")
    top = sorted([r for r in fm_rows if r["시장"] == name and r["특징"] != "평균 R2"], key=lambda r: -abs(r["t"]))[:8]
    C.p("    " + ", ".join(f"{r['특징']} {r['평균 계수']:+.3f}(t {r['t']:.1f})" for r in top))
    # 그림 특징 하나씩의 IC(다음 5일·21일) — BRAIN 재료
    for c in ALLF:
        for tg in ("ret", "ret21"):
            m_, t_, n_ = ic_t(C.ic_series(pr.assign(sc=pr[c]), "sc", tg))
            ic_rows.append({"시장": name, "구분": "특징 단독", "점수": c, "목표": tg, "IC": m_, "t": t_, "날짜 수": n_})
    sur = surrogate_score(pr, fm, ALLF)
    ps = with_score(pr, sur)
    m_, t_, n_ = ic_t(C.ic_series(ps, "p", tgt))
    C.p(f"  [대리 점수 표본 밖] {name} IC {m_:.4f} t {t_:.2f} (CNN 같은 기간 {ic_t(C.ic_series(pr[pr['d'].isin(ps['d'])], 'p', tgt))[0]:.4f})")
    ic_rows.append({"시장": name, "구분": "대리 모형(표본 밖)", "점수": "대리", "목표": tgt, "IC": m_, "t": t_, "날짜 수": n_})
    # 3) 저변동 결합
    comb = with_score(pr, rk(pr, "p") + rk(pr, "vol20", -1))
    lowv = with_score(pr, -pr["vol20"])
    freq_kw = {"freq": "M", "target": "ret21"}
    items += [(f"CNN({TAG}) 하위10 제외 월간", name, pr, {"q": 0.9, **freq_kw}),
              (f"CNN({TAG}) 상위10 월간", name, pr, dict(freq_kw)),
              ("CNN+저변동 하위10 제외 월간", name, comb, {"q": 0.9, **freq_kw}),
              ("CNN+저변동 하위10 제외 주간", name, comb, {"q": 0.9}),
              ("CNN+저변동 상위10 월간", name, comb, dict(freq_kw)),
              ("저변동 하위10 제외 월간", name, lowv, {"q": 0.9, **freq_kw}),
              ("저변동 상위10 월간", name, lowv, dict(freq_kw)),
              ("대리모형 하위10 제외 월간", name, ps, {"q": 0.9, **freq_kw}),
              ("대리모형 상위10 월간", name, ps, dict(freq_kw))]
    for tag_, sc in [("CNN", pr), ("CNN+저변동", comb), ("저변동", lowv)]:
        m_, t_, n_ = ic_t(C.ic_series(sc, "p", tgt))
        ic_rows.append({"시장": name, "구분": "점수", "점수": tag_, "목표": tgt, "IC": m_, "t": t_, "날짜 수": n_})
    # 5) 국면·연도·크기별 IC
    ic = C.ic_series(pr, "p", tgt)
    b = mk["bench"].fillna(0)
    lvl = (1 + b).cumprod()
    above = (lvl > lvl.rolling(200).mean()).reindex(ic.index, method="ffill")
    for lab, msk in [("지수 200일선 위", above == True), ("지수 200일선 아래", above == False)]:  # noqa: E712
        m_, t_, n_ = ic_t(ic[msk])
        ic_rows.append({"시장": name, "구분": "국면", "점수": lab, "목표": tgt, "IC": m_, "t": t_, "날짜 수": n_})
    for y, s in ic.groupby(ic.index.year):
        m_, t_, n_ = ic_t(s)
        ic_rows.append({"시장": name, "구분": "연도", "점수": str(y), "목표": tgt, "IC": m_, "t": t_, "날짜 수": n_})
    A = mk["AMT"].rolling(60, min_periods=20).mean()
    a60 = A.stack().rename("a60").reset_index()
    a60.columns = ["d", "code", "a60"]
    pa = pr.merge(a60, on=["d", "code"], how="left")
    pa["big"] = pa.groupby("d")["a60"].transform(lambda s: s >= s.median())
    for lab, sub in [("거래대금 상위 절반", pa[pa["big"]]), ("거래대금 하위 절반", pa[~pa["big"]])]:
        m_, t_, n_ = ic_t(C.ic_series(sub, "p", tgt))
        ic_rows.append({"시장": name, "구분": "크기", "점수": lab, "목표": tgt, "IC": m_, "t": t_, "날짜 수": n_})
    # 6) 상위 10% 월간에서 상위 5% 종목-달 빼기 (표본 단위, 비용 전, 다음 21일)
    mp = CB.month_points(pr)
    mp = mp[mp["ret21"].notna()].copy()
    mp["ex"] = mp["ret21"] - mp.groupby("d")["ret21"].transform("mean")
    mp["q"] = mp.groupby("d")["p"].rank(pct=True, ascending=False)
    sel = mp[mp["q"] <= 0.1]
    bot = mp[mp["q"] > 0.9]
    cut = sel["ex"].quantile(0.95)
    for lab, s in [("상위10 전체", sel), ("상위10 중 수익 상위 5% 종목-달 뺌", sel[sel["ex"] < cut]),
                   ("하위10 전체", bot), ("하위10 중 수익 하위 5% 종목-달 뺌", bot[bot["ex"] > bot["ex"].quantile(0.05)])]:
        g = s.groupby("d")["ex"].mean()
        cut_rows.append({"시장": name, "구분": lab, "월 평균 초과": g.mean(), "t": g.mean() / g.std() * np.sqrt(len(g)), "종목-달": len(s)})
    C.p(f"  [{name}] 1·3·5·6 끝 {time.time() - t0:.0f}초")

df = EC.run(f"3_{TAG}", items, cost_mults=(1.0, 2.0), log=C.p)
pd.DataFrame(fm_rows).to_csv(C.OUT / f"3_{TAG}_대리모형_계수.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ic_rows).to_csv(C.OUT / f"3_{TAG}_IC.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(cut_rows).to_csv(C.OUT / f"3_{TAG}_상위5퍼_제거.csv", index=False, encoding="utf-8-sig")
# 4) 요인 회귀
for name in ["KR", "US"]:
    mk = EC.mk_of(name)
    f, fcols = CB.factors(mk)
    pr = H[name]
    comb = with_score(pr, rk(pr, "p") + rk(pr, "vol20", -1))
    for lab, sc, kw in [(f"CNN({TAG}) 하위10 제외 월간", pr, {"q": 0.9, "freq": "M"}), (f"CNN({TAG}) 상위10 월간", pr, {"freq": "M"}),
                        ("CNN+저변동 하위10 제외 월간", comb, {"q": 0.9, "freq": "M"}), ("CNN 기본 주간 상위10", pr, {})]:
        start = sc["d"].min()
        met, res, W, WS = C.evaluate(mk, sc, EC.ew_of(name, start), lab, **kw)
        r = res["ret"][res["ret"].index >= start]
        row = CB.freg(r, f, fcols)
        # 롱숏(비용 전) 요인 회귀
        Rr = mk["R"].astype("float64").fillna(0.0)
        resb = C.E.backtest(Rr, mk["rf"], WS, cost=0.0, end=mk["U"].index[-1])
        resl = C.E.backtest(Rr, mk["rf"], W, cost=0.0, end=mk["U"].index[-1])
        ls = (resl["ret"] - resb["ret"].reindex(resl["ret"].index).fillna(0))
        ls = ls[ls.index >= start]
        row2 = CB.freg(ls, f, fcols, excess=False)
        fac_rows.append({"시장": name, "설정": lab, "대상": "매수(비용 뒤)", **row})
        fac_rows.append({"시장": name, "설정": lab, "대상": "롱숏(비용 전)", **row2})
        C.p(f"  [요인] {name} {lab}: 매수 알파 {row['알파(연)']:+.1%} (t {row['알파t']:.2f}) / 롱숏 알파 {row2['알파(연)']:+.1%} (t {row2['알파t']:.2f}) "
            + " ".join(f"{c} {row2[c]:+.2f}({row2[c + '_t']:.1f})" for c in fcols))
pd.DataFrame(fac_rows).to_csv(C.OUT / f"3_{TAG}_요인회귀.csv", index=False, encoding="utf-8-sig")
for r in ic_rows:
    if r["구분"] in ("점수", "국면", "크기", "대리 모형(표본 밖)"):
        C.p(f"  [IC] {r['시장']} {r['구분']} {r['점수']}: {r['IC']:.4f} (t {r['t']:.2f}, {r['날짜 수']})")
for r in cut_rows:
    C.p(f"  [꼬리] {r['시장']} {r['구분']}: 월 {r['월 평균 초과']:+.2%} (t {r['t']:.2f}, {r['종목-달']})")
C.p(f"끝 {time.time() - t0:.0f}초")
