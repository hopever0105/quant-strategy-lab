# -*- coding: utf-8 -*-
"""8단계: 추가 실험 (한국, 3년 보유, 워크포워드 점수만 사용)
실험1 거래대금 상위 50%만: 매수일 20일 평균 거래대금이 그해 상위 50%인 종목만으로 학습·시험·비교(전 종목 동일가중도 같은 범위)
       + 원래(전 종목) 규칙이 고른 종목 중 거래대금 하위 50% 비중
추가  시총 맞춘 무작위 대조: 해마다 고른 종목과 시총 5분위 구성이 같게 무작위로 200회 → 수익이 '작은 회사 효과'뿐인지
실험2 피하기 + 고르기: 80% 손실 위험 점수 상위 20%를 먼저 빼고, 남은 종목에서 트레이너 점수 상위(전체의 10% 개수)를 고름
출력: results/8_실험_요약.csv, 8_연도별.csv, 8_시총맞춘무작위.csv, 8_누적_결합.png
"""
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

import data as D
from step5_validate import prep
from step7_portfolio import wf_scores, build, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

H = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # 보유 연수 (python 파일 1 → 1년)
SUF = "" if H == 3 else f"_{H}년"
PICKS = [("트레이너상위_LGB", "트레이너|상위10%", "B"), ("텐배거상위_결정나무", "텐배거|상위10%", "C"),
         ("샤프상위_LGB", "샤프|상위10%", "B")]
if H == 1:   # 1년은 수익·샤프 상위가 가장 강했음
    PICKS = [("수익상위_LGB", "수익|상위10%", "B"), ("샤프상위_LGB", "샤프|상위10%", "B"),
             ("트레이너상위_LGB", "트레이너|상위10%", "B")]


def pick_top(df, sc, years, frac=0.10, pool=None):
    out = {}
    for Y in years:
        g = df[df["연도"] == Y]
        if pool is not None:
            g = g[g.index.isin(pool)]
        n = int(round(frac * (df["연도"] == Y).sum()))
        s = sc.reindex(g.index).dropna()
        out[Y] = list(g.loc[s.sort_values(ascending=False).index[:n], "종목코드"])
    return out


def main():
    c, _ = D.load_prices()
    dates = c.index
    kr = D.load_kospi(dates).pct_change().fillna(0)
    rf = D.load_rf(dates)
    df, P, kc = prep(H)
    liq = df.groupby("연도")["log거래대금"].rank(pct=True)
    rows, yrows, rnd = [], [], []
    rng = np.random.default_rng(0)

    def record(name, sel, ew, note):
        r = build(c, dates, sel, H)
        re = build(c, dates, ew, H)
        s = stats(r, rf, kr, re)
        mid = 2015
        r2 = build(c, dates, {y: v for y, v in sel.items() if y >= mid}, H)
        e2 = build(c, dates, {y: v for y, v in ew.items() if y >= mid}, H)
        s2 = stats(r2, rf, kr, e2)
        s.update({"이름": name, "비고": note, "평균종목수": np.mean([len(v) for v in sel.values()]),
                  "2015~ 전종목대비 알파%": s2["전종목대비 알파%(연)"], "2015~ 전종목대비 t": s2["전종목대비 알파t"],
                  "2015~ 코스피대비 알파%": s2["코스피대비 알파%(연)"], "2015~ 코스피대비 t": s2["코스피대비 알파t"]})
        rows.append(s)
        yb = (1 + r).groupby(r.index.year).prod() - 1
        ye = (1 + re.reindex(r.index).fillna(0)).groupby(r.index.year).prod() - 1
        for y in yb.index:
            yrows.append({"이름": name, "연도": y, "전략%": yb[y] * 100, "비교군%": ye[y] * 100})
        return r, re

    scores = {}
    for nm, lab, model in PICKS:
        sc = wf_scores(df, P, H, lab, model)
        scores[nm] = sc
        years = sorted(df.loc[sc.notna(), "연도"].unique())
        ew_all = {Y: list(df.loc[df["연도"] == Y, "종목코드"]) for Y in years}
        sel = pick_top(df, sc, years)
        # 원래 규칙의 거래대금 하위 50% 비중
        idx_sel = df[df["종목코드"].isin(sum(sel.values(), [])) & df["연도"].isin(years)]
        share_low = np.mean([(liq[df.index[(df["연도"] == Y) & df["종목코드"].isin(sel[Y])]] <= 0.5).mean() for Y in years])
        record(f"{nm} (전 종목)", sel, ew_all, f"고른 종목 중 거래대금 하위 50% 비중 {share_low * 100:.0f}%")
        # 실험1: 거래대금 상위 50%만으로 학습·시험
        keep = liq > 0.5
        dfL, PL = df[keep], P[keep]
        scL = wf_scores(dfL, PL, H, lab, model)
        yL = sorted(dfL.loc[scL.notna(), "연도"].unique())
        ewL = {Y: list(dfL.loc[dfL["연도"] == Y, "종목코드"]) for Y in yL}
        selL = {}
        for Y in yL:
            g = dfL[dfL["연도"] == Y]
            n = int(round(0.10 * len(g)))
            selL[Y] = list(g.loc[scL.reindex(g.index).sort_values(ascending=False).index[:n], "종목코드"])
        record(f"{nm} (거래대금 상위 50%만)", selL, ewL, "학습·시험·비교군 모두 상위 50%")
        # 추가: 시총 맞춘 무작위
        mq = df.groupby("연도")["log시총"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
        base_r = build(c, dates, sel, H)
        base_c = (1 + base_r).prod() ** (252 / len(base_r)) - 1
        cg = []
        for i in range(200):
            rs = {}
            for Y in years:
                g = df[df["연도"] == Y]
                q_sel = mq[g.index[g["종목코드"].isin(sel[Y])]].value_counts()
                pick = []
                for q, k in q_sel.items():
                    pool = g.loc[mq[g.index] == q, "종목코드"].values
                    pick += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
                rs[Y] = pick
            rr = build(c, dates, rs, H)
            cg.append((1 + rr).prod() ** (252 / len(rr)) - 1)
        rnd.append({"이름": nm, "전략CAGR%": base_c * 100, "시총맞춘무작위 중앙%": np.median(cg) * 100,
                    "무작위 5%": np.percentile(cg, 5) * 100, "무작위 95%": np.percentile(cg, 95) * 100,
                    "전략 백분위": (np.array(cg) < base_c).mean() * 100,
                    "고른 종목 시총 5분위 분포(소→대)": str((mq[df.index[df["종목코드"].isin(sum(sel.values(), []))]]
                                                    .value_counts(normalize=True).sort_index() * 100).round(0).tolist())})
        print(nm, "완료", flush=True)
    # 실험2: 피하기 + 고르기
    sc_bad = wf_scores(df, P, H, "나쁨_80%이상손실", "B")
    sc_t = scores["트레이너상위_LGB"]
    years = sorted(df.loc[sc_t.notna() & sc_bad.notna(), "연도"].unique())
    ew = {Y: list(df.loc[df["연도"] == Y, "종목코드"]) for Y in years}
    pool = set()
    for Y in years:
        g = df[df["연도"] == Y]
        b = sc_bad.reindex(g.index).rank(pct=True)
        pool |= set(g.index[b <= 0.80])
    sel_t = pick_top(df, sc_t, years)
    sel_c = pick_top(df, sc_t, years, pool=pool)
    avoid = {Y: list(df.loc[df.index.isin(pool) & (df["연도"] == Y), "종목코드"]) for Y in years}
    r_t, r_e = record("트레이너상위_LGB (같은 시험 연도)", sel_t, ew, "실험2 비교 기준")
    r_c, _ = record("피하기20% + 트레이너상위", sel_c, ew, "80% 손실 위험 상위 20% 먼저 제외")
    r_a, _ = record("피하기20%만 (나머지 전부)", avoid, ew, "참고")
    ov = np.mean([len(set(sel_t[Y]) & set(sel_c[Y])) / max(len(sel_t[Y]), 1) for Y in years])
    rows[-2]["비고"] += f", 원래 선택과 겹침 {ov * 100:.0f}%"
    fig, ax = plt.subplots(figsize=(10, 5))
    for nm, rr in [("트레이너 상위", r_t), ("피하기 20% + 트레이너 상위", r_c), ("전 종목 동일가중", r_e),
                   ("코스피", kr.reindex(r_t.index).fillna(0))]:
        ax.plot((1 + rr).cumprod(), label=nm)
    ax.set_yscale("log")
    ax.set_title(f"피하기 + 고르기 결합 ({H}년 보유, 워크포워드)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(D.OUT / f"8_누적_결합{SUF}.png", dpi=130)
    S = pd.DataFrame(rows)
    first = ["이름", "비고"]
    S = S[first + [k for k in S.columns if k not in first]]
    S.round(3).to_csv(D.OUT / f"8_실험_요약{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yrows).round(2).to_csv(D.OUT / f"8_연도별{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rnd).round(2).to_csv(D.OUT / f"8_시총맞춘무작위{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 360)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    print(S.round(2).to_string(index=False))
    print(pd.DataFrame(rnd).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
