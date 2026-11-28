# -*- coding: utf-8 -*-
"""보완 3회차 + 최종 실행

보완점(보완 2 결과를 보고 떠오른 것 전부)
1 대조군: 가장 흔한 단순 규칙인 '지수 200일선 아래면 현금'(같은 21조각 월 판단)과 비교 — 체크리스트가 단순 추세 규칙보다 나은지
2 V자 반등 놓침 보완: 체크리스트 3개 이상이어도 지수가 200일선(또는 100일선) 위면 주식 유지(현금은 '조건 3개 이상 + 추세 꺾임'일 때만)
3 통계 검정: 정상 블록 부트스트랩(평균 블록 63일, 2,000번)으로 '전략 샤프 − 보유 샤프'의 신뢰구간·한쪽 p값
4 연 단위 재선택 표본 밖: 매년 초 그때까지 자료만으로 81개 설정 중 샤프 최고를 골라 그해에 적용(2012~) vs 기본 설정 고정
5 최종 설정의 연도별 수익·연도별 기여, 전략−보유 월 차이 상위 5% 달 제거 후 남는 연 초과수익
6 최종 설정을 코스피·3배·비용 2배에 적용, 무작위 원형 이동 대조 다시
7 보고서용 차트

최종 후보 결정 규칙(돌리기 전에 정함): 기본은 '체크리스트 21조각'. 2번 변형이 S&P500·나스닥100 모두 두 기간(2007~2015, 2016~)에서
샤프가 21조각보다 높을 때만 최종으로 바꾼다.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import v2_lib as L  # noqa: E402
from v2_step14_r2 import tranche, total_return_px, episodes  # noqa: E402

RES, CH = L.RES, L.CH
OUT = []
RNG = np.random.default_rng(20261124)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def p(s):
    OUT.append(s)
    print(s, flush=True)


def one(sig, px, rate, a="2007-01-01", b="2026-12-31", cost=C.COST):
    r, pos, bh, rr = L.run(sig, px, rate, a, b, cost=cost)
    return L.met(r, bh, rr, pos), r, pos, bh, rr


def sigs(A, px_key):
    d, us = A["d"], A["us"]
    cnt = L.conditions(d).sum(axis=1)
    px = us[px_key].ffill()
    ma200 = px > px.rolling(200, min_periods=180).mean()
    ma100 = px > px.rolling(100, min_periods=90).mean()
    raw_ck = (cnt < 3)
    return {
        "체크리스트 21조각": tranche(raw_ck.astype(float)),
        "200일선 21조각(대조군)": tranche(ma200.astype(float)),
        "체크리스트+200일선 재진입 21조각": tranche((raw_ck | ma200).astype(float)),
        "체크리스트+100일선 재진입 21조각": tranche((raw_ck | ma100).astype(float)),
        "체크리스트(월말)": L.sig_checklist(d),
    }


def block_boot(r, b, rate, n=2000, mean_block=63):
    """정상 블록 부트스트랩: 같은 날짜 묶음으로 전략·보유 동시 재표본 → 샤프 차이 분포"""
    rf = rate.shift(1).reindex(r.index).fillna(0) / 100 / 252
    x = (r - rf).values
    y = (b.reindex(r.index) - rf).values
    N = len(x)
    pgeo = 1 / mean_block
    diffs = np.empty(n)
    ar = np.arange(N)
    for k in range(n):
        brk = RNG.random(N) < pgeo
        brk[0] = True
        bid = np.cumsum(brk) - 1
        bstart_pos = ar[brk]
        starts = RNG.integers(N, size=len(bstart_pos))
        idx = (starts[bid] + (ar - bstart_pos[bid])) % N
        xs, ys = x[idx], y[idx]
        diffs[k] = xs.mean() / xs.std() * np.sqrt(252) - ys.mean() / ys.std() * np.sqrt(252)
    obs = x.mean() / x.std() * np.sqrt(252) - y.mean() / y.std() * np.sqrt(252)
    return obs, np.percentile(diffs, [2.5, 50, 97.5]), (diffs <= 0).mean()


def main():
    A = L.load_all()
    us, kr = A["us"], A["kr"]
    TR = total_return_px(A)
    idxs = (("S&P500", "spx"), ("나스닥100", "ndx"))

    # ---------------- 1·2 대조군·재진입 변형
    p("== 1·2 200일선 대조군·추세 재진입 변형 (가격지수 1배) ==")
    rows, R = [], {}
    S_all = {}
    for iname, k in idxs:
        S = sigs(A, k)
        S_all[iname] = S
        for sn, s in S.items():
            for pname, (a, b) in list(L.PERIODS.items())[:3]:
                m, r, pos, bh, rr = one(s, us[k], us["DFF"], a, b)
                mb = L.met(bh, None, rr)
                rows.append({"지수": iname, "전략": sn, "기간": pname, **m, "보유 CAGR": mb["CAGR"], "보유 MDD": mb["MDD"],
                             "보유 샤프": mb["샤프"]})
                if pname == "전체":
                    R[(iname, sn)] = (r, pos, bh, rr)
    T1 = pd.DataFrame(rows)
    T1.to_csv(RES / "v2_15_1_control.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for (iname, sn), g in T1.groupby(["지수", "전략"], sort=False):
        a0 = g[g["기간"] == "전체"].iloc[0]
        a1 = g[g["기간"] == "2007~2015"].iloc[0]
        a2 = g[g["기간"] == "2016~"].iloc[0]
        p(f"[{iname} | {sn}] {L.fmt(a0)} / 샤프 2007~2015 {a1['샤프']:.2f}({a1['보유 샤프']:.2f}), 2016~ {a2['샤프']:.2f}({a2['보유 샤프']:.2f})")
    # 최종 후보 결정
    better = True
    for iname, _ in idxs:
        for pn in ("2007~2015", "2016~"):
            g = T1[(T1["지수"] == iname) & (T1["기간"] == pn)].set_index("전략")
            if not g.loc["체크리스트+200일선 재진입 21조각", "샤프"] > g.loc["체크리스트 21조각", "샤프"]:
                better = False
    FINAL = "체크리스트+200일선 재진입 21조각" if better else "체크리스트 21조각"
    p(f"최종 설정(미리 정한 규칙): {FINAL}")

    # ---------------- 3 블록 부트스트랩
    p("== 3 블록 부트스트랩(평균 블록 63일, 2,000번): 샤프 차이(전략 − 보유) ==")
    rows = []
    for iname, k in idxs:
        for sn in (FINAL, "200일선 21조각(대조군)", "체크리스트(월말)"):
            r, pos, bh, rr = R[(iname, sn)]
            obs, ci, pv = block_boot(r, bh, rr)
            rows.append({"지수": iname, "전략": sn, "샤프 차이": obs, "2.5%": ci[0], "중간값": ci[1], "97.5%": ci[2], "한쪽 p": pv})
            p(f"[{iname} | {sn}] 샤프 차이 {obs:+.2f}, 95% 구간 [{ci[0]:+.2f}, {ci[2]:+.2f}], 한쪽 p {pv:.3f}")
    pd.DataFrame(rows).to_csv(RES / "v2_15_3_bootstrap.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---------------- 4 연 단위 재선택
    p("== 4 연 단위 재선택(확장 창, 2012~) vs 기본 고정 ==")
    d = A["d"]
    settings = list(product((30, 50, 80), (42, 63, 126), (150, 200, 250), (42, 63, 126)))
    rows = []
    for iname, k in idxs:
        px = us[k]
        ma200 = px.ffill() > px.ffill().rolling(200, min_periods=180).mean()
        rets = {}
        for st in settings:
            cnt = L.conditions(d, ad_win=st[0], cr_win=st[1], cu_win=st[2], ff_lag=st[3]).sum(axis=1)
            raw = (cnt < 3)
            if FINAL.startswith("체크리스트+200"):
                raw = raw | ma200
            r, *_ = L.run(tranche(raw.astype(float)), px, us["DFF"], "2007-01-01", "2026-12-31")
            rets[st] = r
        Rm = pd.DataFrame(rets)
        rf = us["DFF"].shift(1).reindex(Rm.index).fillna(0) / 100 / 252
        ex = Rm.sub(rf, axis=0)
        wf, picks = [], []
        for y in range(2012, 2027):
            past = ex.loc[:f"{y - 1}-12-31"]
            sh = past.mean() / past.std()
            best = sh.idxmax()
            picks.append((y, best))
            wf.append(Rm.loc[str(y), best])
        wf = pd.concat(wf)
        dflt = Rm.loc["2012-01-01":, (50, 63, 200, 63)]
        _, _, _, bh, rr = one(pd.Series(1.0, index=us.index), px, us["DFF"], "2012-01-01", "2026-12-31")
        m_wf, m_df, m_bh = C.metrics(wf, None, rr), C.metrics(dflt, None, rr), C.metrics(bh, None, rr)
        rows.append({"지수": iname, "재선택 CAGR": m_wf["CAGR"], "재선택 샤프": m_wf["샤프"], "재선택 MDD": m_wf["MDD"],
                     "기본 CAGR": m_df["CAGR"], "기본 샤프": m_df["샤프"], "기본 MDD": m_df["MDD"],
                     "보유 CAGR": m_bh["CAGR"], "보유 샤프": m_bh["샤프"], "보유 MDD": m_bh["MDD"],
                     "고른 설정": "; ".join(f"{y}:{b}" for y, b in picks)})
        p(f"[{iname}] 2012~ 재선택 CAGR {m_wf['CAGR']:.1%}·샤프 {m_wf['샤프']:.2f}·MDD {m_wf['MDD']:.1%} / 기본 고정 {m_df['CAGR']:.1%}·"
          f"{m_df['샤프']:.2f}·{m_df['MDD']:.1%} / 보유 {m_bh['CAGR']:.1%}·{m_bh['샤프']:.2f}·{m_bh['MDD']:.1%}; 고른 설정 바뀐 횟수 "
          f"{sum(1 for i in range(1, len(picks)) if picks[i][1] != picks[i - 1][1])}")
    pd.DataFrame(rows).to_csv(RES / "v2_15_4_walkforward.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---------------- 5 연도별·기여·상위 달 제거
    p(f"== 5 최종 설정({FINAL}) 연도별·상위 5% 달 제거 ==")
    yr_rows = {}
    for iname, k in idxs:
        r, pos, bh, rr = R[(iname, FINAL)]
        yr_rows[f"{iname} 전략"] = r
        yr_rows[f"{iname} 보유"] = bh
        yr_rows[f"{iname} 200일선"] = R[(iname, "200일선 21조각(대조군)")][0]
        mr = (1 + r).groupby(r.index.to_period("M")).prod() - 1
        mb = (1 + bh).groupby(bh.index.to_period("M")).prod() - 1
        diff = mr - mb
        cut = diff.quantile(0.95)
        keep = diff[diff < cut]
        p(f"[{iname}] 월 차이 평균 {diff.mean() * 12:+.1%}/년, 상위 5% 달({int((diff >= cut).sum())}개) 빼면 {keep.mean() * 12:+.1%}/년; "
          f"차이 상위 달: " + ", ".join(f"{str(i)} {v:+.1%}" for i, v in diff.sort_values().tail(5)[::-1].items()))
        # 전략 자체 일수익 상위 5% 날 제거 vs 보유 상위 5% 날 제거
        hi_s = r[r < r.quantile(0.95)]
        hi_b = bh[bh < bh.quantile(0.95)]
        p(f"  일수익 상위 5% 날 제거 후 연평균: 전략 {hi_s.mean() * 252:.1%} vs 보유 {hi_b.mean() * 252:.1%}")
    Y = C.yearly(yr_rows)
    for iname, _ in idxs:
        Y[f"{iname} 차이"] = Y[f"{iname} 전략"] - Y[f"{iname} 보유"]
    Y.to_csv(RES / "v2_15_5_yearly.csv", encoding="utf-8-sig", float_format="%.4f")
    for iname, _ in idxs:
        dcol = Y[f"{iname} 차이"]
        p(f"[{iname}] 보유를 이긴 해 {int((dcol > 0).sum())}/{len(dcol)}, 차이 상위 3년: " +
          ", ".join(f"{i} {v:+.1%}" for i, v in dcol.sort_values().tail(3)[::-1].items()) + "; 하위 3년: " +
          ", ".join(f"{i} {v:+.1%}" for i, v in dcol.sort_values().head(3).items()))
    p("연도별(전략/보유): " + " | ".join(
        f"{y}: S&P {Y.loc[y, 'S&P500 전략']:.1%}/{Y.loc[y, 'S&P500 보유']:.1%}, 나스닥 {Y.loc[y, '나스닥100 전략']:.1%}/{Y.loc[y, '나스닥100 보유']:.1%}"
        for y in Y.index))

    # ---------------- 6 코스피·3배·비용 2배·배당 포함·무작위
    p("== 6 최종 설정 적용 범위 ==")
    rows = []
    d = A["d"]
    cnt = L.conditions(d).sum(axis=1)
    for iname, k in idxs:
        s = S_all[iname][FINAL]
        for lab, px in (("1배", us[k].ffill()), ("3배", C.lev3(us[k].ffill(), us["DFF"])),
                        ("배당 포함", TR["SPY" if k == "spx" else "QQQ"])):
            for cm in (1, 2):
                for pname, (a, b) in L.PERIODS.items():
                    m, r, pos, bh, rr = one(s, px, us["DFF"], a, b, cost=C.COST * cm)
                    mb = L.met(bh, None, rr)
                    rows.append({"지수": iname, "판": lab, "비용배수": cm, "기간": pname, **m, "보유 CAGR": mb["CAGR"],
                                 "보유 MDD": mb["MDD"], "보유 샤프": mb["샤프"]})
    # 코스피: 미국 신호를 한국 날짜로 (재진입 변형이면 코스피 200일선 사용)
    kp = kr["kospi"].ffill()
    raw = (cnt < 3)
    if FINAL.startswith("체크리스트+200"):
        rk = L.us_to_kr(raw.astype(float), kr.index).astype(bool) | (kp > kp.rolling(200, min_periods=180).mean())
    else:
        rk = L.us_to_kr(raw.astype(float), kr.index).astype(bool)
    sk = tranche(rk.astype(float))
    for cm in (1, 2):
        for pname, (a, b) in L.PERIODS.items():
            m, r, pos, bh, rr = one(sk, kp, A["kr_rate"], a, b, cost=C.COST * cm)
            mb = L.met(bh, None, rr)
            rows.append({"지수": "코스피", "판": "1배", "비용배수": cm, "기간": pname, **m, "보유 CAGR": mb["CAGR"],
                         "보유 MDD": mb["MDD"], "보유 샤프": mb["샤프"]})
    T6 = pd.DataFrame(rows)
    T6.to_csv(RES / "v2_15_6_final_scope.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T6.iterrows():
        if r["비용배수"] == 1 or r["기간"] == "전체":
            p(f"[{r['지수']} {r['판']} | {r['기간']} | 비용 {r['비용배수']}배] {L.fmt(r)} / 보유 {r['보유 CAGR']:.1%}·{r['보유 MDD']:.1%}·{r['보유 샤프']:.2f}")
    # 무작위 원형 이동
    rand_store = {}
    for iname, k in idxs:
        r, pos, bh, rr = R[(iname, FINAL)]
        st = S_all[iname][FINAL].reindex(bh.index).ffill().fillna(1).values
        ar = us[k].ffill().pct_change().reindex(bh.index)
        sh = []
        for _ in range(1000):
            kk = RNG.integers(252, len(st) - 252)
            r2, _ = C.backtest(pd.Series(np.roll(st, kk), index=bh.index), ar, rr)
            sh.append(C.metrics(r2, None, rr)["샤프"])
        sh = np.array(sh)
        m = C.metrics(r, None, rr)
        rand_store[iname] = (sh, m["샤프"])
        p(f"[{iname}] 무작위 원형 이동 1,000개: 샤프 {m['샤프']:.2f} vs 중간값 {np.median(sh):.2f}, 백분위 {(sh < m['샤프']).mean() * 100:.0f}")

    # ---------------- 7 차트
    charts(A, R, FINAL, Y, rand_store, idxs)
    (RES / "v2_15_r3_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


def charts(A, R, FINAL, Y, rand_store, idxs):
    us = A["us"]
    # 1 누적 수익(로그) + 낙폭
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), gridspec_kw={"height_ratios": [2.2, 1]}, sharex="col")
    for j, (iname, k) in enumerate(idxs):
        for sn, col, lab in (("보유", "gray", "매수 후 보유"), ("200일선 21조각(대조군)", "#c58b2b", "200일선(대조군)"),
                             (FINAL, "#1f6f8b", "최종: " + FINAL.replace(" 21조각", ""))):
            r = R[(iname, FINAL)][2] if sn == "보유" else R[(iname, sn)][0]
            eq = (1 + r).cumprod()
            ax[0, j].plot(eq, color=col, lw=1.0, label=lab)
            ax[1, j].plot(eq / eq.cummax() - 1, color=col, lw=0.8)
        ax[0, j].set_yscale("log"); ax[0, j].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax[0, j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[0, j].set_title(f"{iname} 1배: 누적 수익(로그)")
        ax[0, j].legend(fontsize=8)
        ax[1, j].set_title("낙폭")
        ax[1, j].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(CH / "v2_01_final_equity_drawdown.png", dpi=130)
    plt.close(fig)
    # 2 판단일 민감도
    T = pd.read_csv(RES / "v2_13_1_offsets.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, iname in enumerate(("S&P500", "나스닥100")):
        x = T[(T["지수"] == iname)]
        labels = [("월말" if str(v) == "0" else (f"{v}일 전" if str(v).isdigit() else ("매주" if v == "주" else "매일"))) for v in x["판단일"]]
        ax[j].bar(range(len(x)), x["샤프"], color=["#1f6f8b" if str(v).isdigit() else "#c58b2b" for v in x["판단일"]])
        bh = R[(iname, FINAL)][2]
        ax[j].axhline(C.metrics(bh, None, R[(iname, FINAL)][3])["샤프"], color="gray", ls="--", lw=1, label="매수 후 보유")
        ax[j].set_xticks(range(len(x)))
        ax[j].set_xticklabels(labels, rotation=90, fontsize=7)
        ax[j].set_title(f"{iname}: 체크리스트 판단일별 샤프")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "v2_02_decision_day.png", dpi=130)
    plt.close(fig)
    # 3 파라미터 81개 분포
    P = pd.read_csv(RES / "v2_13_2_params.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, iname in enumerate(("S&P500", "나스닥100")):
        x = P[(P["전략"] == "체크리스트") & (P["지수"] == iname)]
        for k, col in ((3, "#1f6f8b"), (2, "#c58b2b")):
            ax[j].hist(x[x["문턱"] == k]["샤프"], bins=20, alpha=0.6, color=col, label=f"4개 중 {k}개 이상이면 현금")
        ax[j].axvline(x["보유 샤프"].iloc[0], color="gray", ls="--", label="매수 후 보유")
        ax[j].set_title(f"{iname}: 설정 81개별 샤프 분포")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "v2_03_param_dist.png", dpi=130)
    plt.close(fig)
    # 4 무작위 대조
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, (iname, _) in enumerate(idxs):
        sh, obs = rand_store[iname]
        ax[j].hist(sh, bins=40, color="#bbbbbb")
        ax[j].axvline(obs, color="#1f6f8b", lw=2, label=f"최종 설정 {obs:.2f}")
        ax[j].set_title(f"{iname}: 같은 비중 무작위 현금 보유 1,000개의 샤프")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "v2_04_random_control.png", dpi=130)
    plt.close(fig)
    # 5 하락 구간별
    E = pd.read_csv(RES / "v2_14_6_episodes.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for j, iname in enumerate(("S&P500", "나스닥100")):
        x = E[(E["지수"] == iname) & (E["전략"] == "체크리스트 21조각")].reset_index(drop=True)
        w = 0.2
        i = np.arange(len(x))
        ax[j].bar(i - 1.5 * w, x["고점→저점 보유"], w, color="gray", label="고점→저점 보유")
        ax[j].bar(i - 0.5 * w, x["고점→저점 전략"], w, color="#1f6f8b", label="고점→저점 전략")
        ax[j].bar(i + 0.5 * w, x["저점→6개월 보유"], w, color="#bbbbbb", label="저점→6개월 보유")
        ax[j].bar(i + 1.5 * w, x["저점→6개월 전략"], w, color="#7fb3c8", label="저점→6개월 전략")
        ax[j].set_xticks(i)
        ax[j].set_xticklabels([str(t)[:7] for t in x["저점"]], fontsize=8)
        ax[j].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax[j].set_title(f"{iname}: 낙폭 15% 이상 구간 (체크리스트 21조각)")
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CH / "v2_05_episodes.png", dpi=130)
    plt.close(fig)
    # 6 이벤트 강건성
    B = pd.read_csv(RES / "v2_12B_events_robust.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for j, iname in enumerate(("S&P500", "나스닥100", "코스피")):
        x = B[(B["구분"] == "전부") & (B["지수"] == iname)]
        labs, ev, base = [], [], []
        for _, r in x.iterrows():
            labs.append(f"{r['문턱']} 아래\n{r['기간']}")
            ev.append(r["12개월 중간값"])
            base.append(r["아무 날 12개월 중간값"])
        i = np.arange(len(labs))
        ax[j].bar(i - 0.2, ev, 0.4, color="#1f6f8b", label="첫 도달 다음 날 매수")
        ax[j].bar(i + 0.2, base, 0.4, color="gray", label="아무 날 매수")
        ax[j].set_xticks(i)
        ax[j].set_xticklabels(labs, fontsize=6)
        ax[j].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax[j].set_title(f"{iname}: 12개월 수익 중간값")
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CH / "v2_06_event_robust.png", dpi=130)
    plt.close(fig)
    # 7 연도별 차이
    fig, ax = plt.subplots(figsize=(12, 4))
    i = np.arange(len(Y))
    ax.bar(i - 0.2, Y["S&P500 차이"], 0.4, color="#1f6f8b", label="S&P500 (전략 − 보유)")
    ax.bar(i + 0.2, Y["나스닥100 차이"], 0.4, color="#c58b2b", label="나스닥100 (전략 − 보유)")
    ax.set_xticks(i)
    ax.set_xticklabels(Y.index, fontsize=8)
    ax.axhline(0, color="black", lw=0.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("최종 설정 연도별 초과 수익")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "v2_07_yearly_excess.png", dpi=130)
    plt.close(fig)
    # 8 3배
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, (iname, k) in enumerate(idxs):
        px3 = C.lev3(us[k].ffill(), us["DFF"])
        s = sigs(A, k)[FINAL]
        r, pos, bh, rr = L.run(s, px3, us["DFF"], "2007-01-01", "2026-12-31")
        ax[j].plot((1 + bh).cumprod(), color="gray", lw=0.9, label="3배 보유")
        ax[j].plot((1 + r).cumprod(), color="#1f6f8b", lw=0.9, label="3배 + 최종 설정")
        ax[j].set_yscale("log"); ax[j].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax[j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[j].set_title(f"{iname} 3배 합성")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "v2_08_lev3.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
