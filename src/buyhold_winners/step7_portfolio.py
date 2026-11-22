# -*- coding: utf-8 -*-
"""7단계: 살아남은 규칙을 실제 포트폴리오로 (워크포워드 점수만 사용)
- 매년 4월 말 그해 점수로 종목을 골라 동일가중으로 사서 H년 보유. 매년 새 묶음을 사므로 H개 묶음이 겹쳐 굴러감(묶음끼리 같은 비중).
- 상장폐지: 마지막 가격에서 현금 (강건성: 상장폐지 = −100%)
- 비용: 묶음마다 살 때 0.15% + 팔 때 0.15% (강건성: 2배)
- 비교: 같은 방식의 전 종목 동일가중, 코스피
- 지표: CAGR·변동성·샤프·최대낙폭·연도별·회전율, 코스피·전종목 대비 알파(월간 회귀, Newey-West t), 이긴 해 수
- 강건성: 비용 2배, 상장폐지 −100%, 상위 5%·20%, 시험 앞뒤 절반, 무작위 대조 200회(같은 해 같은 개수)
출력: results/7_포트폴리오_요약.csv, 7_연도별.csv, 7_무작위대조.csv, 7_누적_<이름>.png, work/7_일별.pkl
"""
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

import data as D
from step5_validate import prep, folds, score_rule, lgb_fit, tree_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

CONFIGS = [   # (이름, 보유, 라벨, 모형, 용도)  — 5단계에서 보정 기준 t 3.75를 넘은 것 + 비교용
    ("트레이너상위_LGB_3년", 3, "트레이너|상위10%", "B", "고르기"),
    ("텐배거상위_결정나무_3년", 3, "텐배거|상위10%", "C", "고르기"),
    ("젠센알파상위_LGB_3년", 3, "젠센알파|상위10%", "B", "고르기"),
    ("수익상위_LGB_3년", 3, "수익|상위10%", "B", "고르기"),
    ("샤프상위_LGB_3년", 3, "샤프|상위10%", "B", "고르기"),
    ("수익상위_LGB_5년(탈락 비교)", 5, "수익|상위10%", "B", "고르기"),
    ("상장폐지피하기_LGB_5년", 5, "나쁨_상장폐지", "B", "피하기"),
    ("80%손실피하기_LGB_5년", 5, "나쁨_80%이상손실", "B", "피하기"),
    # 1년 보유 (python step7_portfolio.py 1 → 결과 파일 끝에 _1년)
    ("수익상위_LGB_1년", 1, "수익|상위10%", "B", "고르기"),
    ("샤프상위_LGB_1년", 1, "샤프|상위10%", "B", "고르기"),
    ("트레이너상위_LGB_1년", 1, "트레이너|상위10%", "B", "고르기"),
    ("텐배거상위_결정나무_1년", 1, "텐배거|상위10%", "C", "고르기"),
    ("80%손실피하기_LGB_1년", 1, "나쁨_80%이상손실", "B", "피하기"),
]
ONLY_H = int(sys.argv[1]) if len(sys.argv) > 1 else None
SUF = f"_{ONLY_H}년" if ONLY_H else ""


def wf_scores(df, P, H, lab, model):
    y = df[lab].astype(bool)
    sc = pd.Series(np.nan, index=df.index)
    for te, tr in folds(sorted(df["연도"].unique()), H, "워크포워드"):
        itr, ite = df["연도"].isin(tr), df["연도"].isin(te)
        if y[itr].sum() < 30:
            continue
        if model == "A":
            sc[ite], _ = score_rule(P[itr], y[itr], df.loc[itr, "연도"], P[ite], H)
        elif model == "C":
            t = tree_fit(P[itr], y[itr])
            sc[ite] = t.predict_proba(P[ite].fillna(0.5).values)[:, 1] + 1e-9 * P[ite].iloc[:, 0].fillna(0.5).values
        else:
            sc[ite] = lgb_fit(P[itr], y[itr]).predict_proba(P[ite].values)[:, 1]
    return sc


def april_end(dates, y):
    d = dates[(dates.year == y) & (dates.month == 4)]
    return d[-1] if len(d) else None


def tranche_curve(c, codes, b, e, cost, delist_zero):
    px = c.loc[b:e, codes]
    last = px.apply(lambda s: s.last_valid_index())
    v = px.ffill() / px.iloc[0]
    if delist_zero:
        for k, d in last.items():
            if d is not None and d < px.index[-5]:
                v.loc[v.index > d, k] = 0.0
    # 비용: 매수일 종가에 사면서 절반, 마지막 날 팔면서 절반. 매수일 가치 = 1(현금)로 두고
    # 매수일 다음 날부터의 수익만 돌려준다(매수일은 앞 묶음의 매도일이라 겹치지 않게).
    v = v * (1 - cost / 2)
    v.iloc[-1] = v.iloc[-1] * (1 - cost / 2)
    val = v.mean(axis=1)
    val.iloc[0] = 1.0 - cost / 2
    full = pd.concat([pd.Series([1.0], index=[val.index[0] - pd.Timedelta(seconds=1)]), val])
    r = full.pct_change().iloc[1:]
    # 매수일 비용은 매수일 다음 날 수익에 합침
    r.iloc[1] = (1 + r.iloc[0]) * (1 + r.iloc[1]) - 1
    return r.iloc[1:].fillna(0.0)


def build(c, dates, sel_by_year, H, cost=0.003, delist_zero=False):
    """sel_by_year: {Y: [codes]} → 일별 포트폴리오 수익 (겹치는 H개 묶음 평균)"""
    trs = {}
    for Y, codes in sel_by_year.items():
        b, e = april_end(dates, Y), april_end(dates, Y + H)
        if e is None:
            e = dates[-1]
        if len(codes) == 0:
            continue
        r = tranche_curve(c, codes, b, e, cost, delist_zero)
        trs[Y] = r
    R = pd.DataFrame(trs)
    port = R.mean(axis=1, skipna=True)
    return port.dropna()


def stats(r, rf, kospi_r, ew_r=None):
    r = r.dropna()
    idx = r.index
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - rf.reindex(idx).fillna(0)
    sharpe = ex.mean() / r.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    out = {"시작": idx[0].date(), "끝": idx[-1].date(), "CAGR%": cagr * 100, "변동성%": vol * 100, "샤프": sharpe,
           "최대낙폭%": mdd * 100}
    m = (1 + r).resample("ME").prod() - 1
    rfm = rf.reindex(idx).fillna(0).resample("ME").sum()
    for nm, b in [("코스피", kospi_r), ("전종목", ew_r)]:
        if b is None:
            continue
        bm = (1 + b.reindex(idx).fillna(0)).resample("ME").prod() - 1
        yv = m - rfm
        Xv = sm.add_constant(bm - rfm)
        fit = sm.OLS(yv.values, Xv.values).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        out[f"{nm}대비 알파%(연)"] = fit.params[0] * 1200
        out[f"{nm}대비 알파t"] = fit.tvalues[0]
        out[f"{nm}대비 베타"] = fit.params[1]
        yr = (1 + r).groupby(idx.year).prod() - 1
        yb = (1 + b.reindex(idx).fillna(0)).groupby(idx.year).prod() - 1
        d = (yr - yb)
        out[f"{nm}대비 이긴해"] = f"{int((d > 0).sum())}/{len(d)}"
        beq = (1 + b.reindex(idx).fillna(0)).cumprod()
        out[f"{nm} CAGR%"] = (beq.iloc[-1] ** (1 / yrs) - 1) * 100
        out[f"{nm} 최대낙폭%"] = (beq / beq.cummax() - 1).min() * 100
    return out


def main():
    c, _ = D.load_prices()
    dates = c.index
    kospi = D.load_kospi(dates)
    kr = kospi.pct_change().fillna(0)
    rf = D.load_rf(dates)
    rows, yrows, rnd_rows = [], [], []
    daily = {}
    rng = np.random.default_rng(0)
    cache = {}
    for name, H, lab, model, use in CONFIGS:
        if (ONLY_H is None and H == 1) or (ONLY_H is not None and H != ONLY_H):
            continue
        if H not in cache:
            cache[H] = prep(H)
        df, P, kc = cache[H]
        sc = wf_scores(df, P, H, lab, model)
        test_years = sorted(df.loc[sc.notna(), "연도"].unique())
        # 묶음 끝이 데이터 끝을 넘는 마지막 연도들도 포함하려면 라벨 없는 해(최근)까지 점수 필요 → 여기서는 라벨 있는 해까지만
        def select(frac, avoid):
            out = {}
            for Y in test_years:
                g = df[df["연도"] == Y]
                s = sc.reindex(g.index)
                if avoid:
                    keep = s.rank(pct=True) <= 1 - frac
                else:
                    keep = s.rank(pct=True, method="first") > 1 - frac
                out[Y] = list(g.loc[keep, "종목코드"])
            return out
        avoid = use == "피하기"
        base_frac = 0.20 if avoid else 0.10
        sel = select(base_frac, avoid)
        ew = {Y: list(df.loc[df["연도"] == Y, "종목코드"]) for Y in test_years}
        r_ew = build(c, dates, ew, H)
        variants = {"기본": build(c, dates, sel, H)}
        variants["비용2배"] = build(c, dates, sel, H, cost=0.006)
        variants["상장폐지−100%"] = build(c, dates, sel, H, delist_zero=True)
        r_ew_dz = build(c, dates, ew, H, delist_zero=True)
        for fr in ([0.10, 0.30] if avoid else [0.05, 0.20]):
            variants[f"비율{int(fr * 100)}%"] = build(c, dates, select(fr, avoid), H)
        for vn, r in variants.items():
            ew_ref = r_ew_dz if vn == "상장폐지−100%" else r_ew
            s = stats(r, rf, kr, ew_ref)
            s.update({"이름": name, "보유": H, "라벨": lab, "모형": model, "용도": use, "변형": vn,
                      "연회전율%(편도)": 100.0 / H, "평균종목수": np.mean([len(v) for v in sel.values()])})
            rows.append(s)
        # 앞뒤 절반
        mid = test_years[len(test_years) // 2]
        for hn, ys in [("시험 앞절반", [y for y in test_years if y < mid]), ("시험 뒷절반", [y for y in test_years if y >= mid])]:
            r = build(c, dates, {y: sel[y] for y in ys}, H)
            s = stats(r, rf, kr, build(c, dates, {y: ew[y] for y in ys}, H))
            s.update({"이름": name, "보유": H, "라벨": lab, "모형": model, "용도": use, "변형": hn})
            rows.append(s)
        base = variants["기본"]
        daily[name] = base
        daily[f"{name}_전종목"] = r_ew
        yb = (1 + base).groupby(base.index.year).prod() - 1
        ye = (1 + r_ew.reindex(base.index).fillna(0)).groupby(base.index.year).prod() - 1
        yk = (1 + kr.reindex(base.index).fillna(0)).groupby(base.index.year).prod() - 1
        for y in yb.index:
            yrows.append({"이름": name, "연도": y, "전략%": yb[y] * 100, "전종목동일%": ye[y] * 100, "코스피%": yk[y] * 100})
        # 무작위 대조: 같은 해 같은 개수 무작위 → CAGR
        cg = []
        n_sel = {Y: len(v) for Y, v in sel.items()}
        for i in range(200):
            rs = {Y: list(rng.choice(ew[Y], size=n_sel[Y], replace=False)) for Y in test_years}
            rr = build(c, dates, rs, H)
            eq = (1 + rr).prod()
            cg.append(eq ** (252 / len(rr)) - 1)
        eqb = (1 + base).prod() ** (252 / len(base)) - 1
        rnd_rows.append({"이름": name, "전략CAGR%": eqb * 100, "무작위 중앙%": np.median(cg) * 100,
                         "무작위 95%": np.percentile(cg, 95) * 100, "전략 백분위": (np.array(cg) < eqb).mean() * 100})
        # 차트
        fig, ax = plt.subplots(figsize=(10, 5))
        for nm, rr in [(name, base), ("전 종목 동일가중(같은 방식)", r_ew), ("코스피", kr.reindex(base.index).fillna(0))]:
            ax.plot((1 + rr).cumprod(), label=nm)
        ax.set_yscale("log")
        ax.set_title(f"{name} — 워크포워드 시험 구간 누적 (로그)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(D.OUT / f"7_누적_{name}.png", dpi=130)
        plt.close(fig)
        print(name, "완료", flush=True)
    S = pd.DataFrame(rows)
    first = ["이름", "변형", "보유", "라벨", "모형", "용도"]
    S = S[first + [c_ for c_ in S.columns if c_ not in first]]
    S.round(3).to_csv(D.OUT / f"7_포트폴리오_요약{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yrows).round(2).to_csv(D.OUT / f"7_연도별{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rnd_rows).round(2).to_csv(D.OUT / f"7_무작위대조{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle(daily, D.WORK / f"7_일별{SUF}.pkl")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(S.round(2).to_string(index=False))
    print(pd.DataFrame(rnd_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
