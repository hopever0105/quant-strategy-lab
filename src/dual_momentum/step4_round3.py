# -*- coding: utf-8 -*-
"""4단계(보완 3회차): 2회차에서 고른 S4(12-1 모멘텀 + 60일 변동성 상위 20% 제외)를 다시 의심하기

질문
 Q1 좋아진 게 모멘텀 덕인가, 변동성 큰 종목을 뺀 덕인가? → '변동성 상위 20% 뺀 유니버스 동일가중'과 비교
 Q2 그 유니버스에서 같은 수를 무작위로 고르면? (200회, 같은 시장 필터) → S4 의 백분위
 Q3 거래비용 0·1·2·3배면?
 Q4 제외 기준(변동성 창 20·60·120일 × 제외 비율 10·20·30%)을 바꾸면?
 Q5 52주 고점 근접(2회차에서 IC 가 가장 꾸준했던 점수)과 순위를 합치면? (앞 절반으로 판단, 뒤 절반 확인)
출력: results/4_*.csv, charts/4_*.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data as D
import engine as E
import setup as S

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
SPLIT = pd.Timestamp("2013-01-01")
Q = 0.2
RNG = np.random.default_rng(20261123)


def lowvol_uni(ctx, uni, win=60, pct=0.2):
    vol = ctx["r"].rolling(win, min_periods=int(win * 0.67)).std()
    out = {}
    for t, u in uni.items():
        v = vol.loc[t, u]
        out[t] = v[v < v.quantile(1 - pct)].index if pct > 0 else u
    return out


def cut(s, a=None, b=None):
    x = s
    if a is not None:
        x = x[x.index >= a]
    if b is not None:
        x = x[x.index < b]
    return x


def periods(ret, rf_d, bench, turn, name):
    rows = []
    for lab, a, b in [("전체", None, None), ("앞(2000~2012)", None, SPLIT), ("뒤(2013~)", SPLIT, None)]:
        m = E.metrics(cut(ret, a, b), rf_d, None if bench is None else cut(bench, a, b),
                      None if turn is None else cut(turn, a, b), name=name)
        m["구간"] = lab
        rows.append(m)
    return rows


def run(ctx, tag):
    pp = S.prep(ctx)
    R, rf, cost, end = ctx["r"], ctx["rf_d"], ctx["cost"], ctx["end"]
    mom = pp["mom"]
    uni_lv = lowvol_uni(ctx, pp["uni"])
    pp_lv = dict(pp, uni=uni_lv)

    def bt(W, c=cost):
        return E.backtest(R, rf, W, cost=c, end=end)

    # 기준선들
    ew_all = bt(S.ew_weights(pp["uni"]))
    ew_lv = bt(S.ew_weights(uni_lv))
    ew_lv_mkt = bt({t: (w if bool(pp["mkt_on"].loc[t]) else w.iloc[0:0]) for t, w in S.ew_weights(uni_lv).items()})
    W4 = S.four_variants(ctx, pp_lv, q=Q)
    s4D = bt(W4["D 듀얼(종목+시장)"])
    s4A = bt(W4["A 상대 모멘텀"])
    s4C = bt(W4["C 듀얼(시장 절대)"])

    # Q1
    q1 = []
    q1 += periods(s4A["ret"], rf, ew_lv["ret"], s4A["turn"], "S4 상대(A) vs 저변동 유니버스 동일가중")
    q1 += periods(s4D["ret"], rf, ew_lv_mkt["ret"], s4D["turn"], "S4 듀얼(D) vs 저변동 동일가중+같은 시장 필터")
    q1 += periods(ew_lv["ret"], rf, ew_all["ret"], ew_lv["turn"], "저변동 동일가중 vs 전체 동일가중")
    q1 += periods(s4D["ret"], rf, ew_all["ret"], s4D["turn"], "S4 듀얼(D) vs 전체 동일가중")
    pd.DataFrame(q1).to_csv(D.OUT / f"4_Q1_모멘텀인가저변동인가_{tag}.csv", index=False, encoding="utf-8-sig")

    # Q2 무작위 (같은 저변동 유니버스에서 같은 개수, 같은 시장 필터)
    k_n = {t: len(w) for t, w in W4["A 상대 모멘텀"].items()}
    sims = []
    for i in range(200):
        W = {}
        for t, u in uni_lv.items():
            k = k_n.get(t, 0)
            if k == 0 or not bool(pp["mkt_on"].loc[t]):
                W[t] = pd.Series(dtype=float)
                continue
            pick = RNG.choice(np.asarray(u), size=min(k, len(u)), replace=False)
            W[t] = pd.Series(1.0 / k, index=pick)
        b = bt(W)
        r_all = b["ret"]
        yrs_b = len(cut(r_all, SPLIT)) / 252
        sims.append(dict(회=i, CAGR=(1 + r_all).prod() ** (252 / len(r_all)) - 1,
                         뒤CAGR=(1 + cut(r_all, SPLIT)).prod() ** (1 / yrs_b) - 1,
                         샤프=(r_all - rf.reindex(r_all.index)).mean() / r_all.std() * np.sqrt(252)))
        if i % 50 == 0:
            print(tag, "무작위", i, flush=True)
    sims = pd.DataFrame(sims)
    rc = s4C["ret"]
    real = dict(CAGR=(1 + rc).prod() ** (252 / len(rc)) - 1,
                뒤CAGR=(1 + cut(rc, SPLIT)).prod() ** (252 / len(cut(rc, SPLIT))) - 1,
                샤프=(rc - rf.reindex(rc.index)).mean() / rc.std() * np.sqrt(252))
    q2 = pd.DataFrame([{**{"항목": k, "S4(C 시장필터)": v, "무작위 중앙": sims[k].median(),
                           "무작위 95%": sims[k].quantile(0.95), "백분위": (sims[k] < v).mean() * 100}} for k, v in real.items()])
    q2.to_csv(D.OUT / f"4_Q2_무작위대조_{tag}.csv", index=False, encoding="utf-8-sig")

    # Q3 비용
    q3 = []
    for mlt in [0, 1, 2, 3]:
        b = bt(W4["D 듀얼(종목+시장)"], c=cost * mlt)
        for m in periods(b["ret"], rf, ew_all["ret"], b["turn"], "S4 듀얼(D)"):
            m["비용 배수"] = mlt
            m["편도 비용"] = cost * mlt
            q3.append(m)
    pd.DataFrame(q3).to_csv(D.OUT / f"4_Q3_비용_{tag}.csv", index=False, encoding="utf-8-sig")

    # Q4 제외 기준
    q4 = []
    for win in [20, 60, 120]:
        for pct in [0.0, 0.1, 0.2, 0.3]:
            u = lowvol_uni(ctx, pp["uni"], win, pct)
            W = S.four_variants(ctx, dict(pp, uni=u), q=Q)["D 듀얼(종목+시장)"]
            b = bt(W)
            for m in periods(b["ret"], rf, ew_all["ret"], b["turn"], "S4 듀얼(D)"):
                m.update(변동성창=win, 제외비율=pct)
                q4.append(m)
        print(tag, "Q4", win, flush=True)
    pd.DataFrame(q4).to_csv(D.OUT / f"4_Q4_제외기준_{tag}.csv", index=False, encoding="utf-8-sig")

    # Q5 52주 고점 결합
    cf = ctx["cf"]
    hi = cf / cf.rolling(252, min_periods=200).max()
    q5 = []
    sc5 = {}
    for t, u in uni_lv.items():
        a = mom.loc[t, u].rank(pct=True)
        b2 = hi.loc[t, u].rank(pct=True)
        sc5[t] = (a + b2) / 2
    S5 = pd.DataFrame(sc5).T
    S3 = hi.loc[list(uni_lv)]
    for nm, sc in [("S4 12-1(저변동 유니버스)", mom.loc[list(uni_lv)]), ("S3 52주고점(저변동 유니버스)", S3), ("S5 12-1+52주고점 평균순위(저변동)", S5)]:
        W = S.four_variants(ctx, pp_lv, q=Q, score=sc)["D 듀얼(종목+시장)"]
        b = bt(W)
        q5 += periods(b["ret"], rf, ew_all["ret"], b["turn"], nm)
    pd.DataFrame(q5).to_csv(D.OUT / f"4_Q5_52주고점결합_{tag}.csv", index=False, encoding="utf-8-sig")

    # 최종 그림·연도별
    rets = {"S4 듀얼(D)": s4D["ret"], "S0 원래 듀얼(D)": bt(S.four_variants(ctx, pp, q=Q)["D 듀얼(종목+시장)"])["ret"],
            "유니버스 동일가중": ew_all["ret"], ctx["bench_name"]: ctx["bench"].loc[s4D["ret"].index]}
    E.yearly(rets).to_csv(D.OUT / f"4_연도별_{tag}.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for k, v in rets.items():
        nav = (1 + v).cumprod()
        ax[0].plot(nav, label=k, lw=2.2 if k.startswith("S4") else 1.2,
                   color="black" if k == ctx["bench_name"] else None, ls="--" if k == ctx["bench_name"] else "-")
        ax[1].plot(nav / nav.cummax() - 1, lw=1.2 if not k.startswith("S4") else 1.8, label=k,
                   color="black" if k == ctx["bench_name"] else None)
    ax[0].set_yscale("log")
    ax[0].set_title(f"{ctx['name']}: 고변동 제외 듀얼 모멘텀 (상위 20%, 비용 후)")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=0.3)
    ax[1].set_title("낙폭")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(D.CHART / f"4_최종_{tag}.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(sims["CAGR"] * 100, bins=30, color="#9bb7d4")
    ax.axvline(real["CAGR"] * 100, color="crimson", lw=2, label=f"S4 {real['CAGR'] * 100:.1f}%")
    ax.set_title(f"{ctx['name']}: 저변동 유니버스 무작위 200회 연수익 분포 (같은 시장 필터)")
    ax.set_xlabel("연수익(%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(D.CHART / f"4_무작위_{tag}.png", dpi=150)
    plt.close(fig)
    pd.to_pickle(rets, D.WORK / f"ret4_{tag}.pkl")
    return pd.DataFrame(q1), q2, pd.DataFrame(q3), pd.DataFrame(q4), pd.DataFrame(q5)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    cols = ["전략", "구간", "연수익(CAGR)", "샤프", "최대낙폭", "알파(연)", "알파 t", "연 회전율(편도)"]
    for tag, fn in [("KR", S.kr_ctx), ("US", S.us_ctx)]:
        ctx = fn()
        q1, q2, q3, q4, q5 = run(ctx, tag)
        print("== Q1", tag); print(q1[cols].round(3).to_string())
        print("== Q2", tag); print(q2.round(3).to_string())
        print("== Q3", tag); print(q3[cols + ["비용 배수"]].round(3).to_string())
        print("== Q4", tag); print(q4[q4["구간"] != "앞(2000~2012)"][cols + ["변동성창", "제외비율"]].round(3).to_string())
        print("== Q5", tag); print(q5[cols].round(3).to_string())
