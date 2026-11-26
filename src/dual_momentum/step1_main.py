# -*- coding: utf-8 -*-
"""1단계: 기본 듀얼 모멘텀 (한국·미국) + 데이터 검사

출력
- results/1_요약.csv          : 전략 4개 + 벤치마크 2개 × 2개 시장
- results/1_연도별_<시장>.csv
- results/1_팩터_<시장>.csv    : 12-1 모멘텀 10분위 상위−하위(비용 전), 순위 IC
- results/0_데이터검사.csv / 0_극단일_<시장>.csv
- charts/1_누적_<시장>.png
- work/ret1_<시장>.pkl         : 일간 수익(다음 단계 비교용)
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


def data_check(ctx, ret_main, W_main, tag):
    rows = []
    r = ctx["r"]
    if ctx["name"] == "한국":
        lim = ctx["lim"].reindex(r.index)
        over = r.abs().gt(lim + 0.005, axis=0)
        rows.append(("가격제한폭 초과 일간 수익(패널 전체, 보정 후)", int(over.sum().sum())))
        rows.append(("액면분할·감자 단절 보정(ohlc_panel)", int((ctx["breaks"]["kind"] == "제한폭초과").sum())))
        rows.append(("단독 급등 보정(ohlc_panel 2차)", int((ctx["breaks"]["kind"] != "제한폭초과").sum())))
        rows.append(("제외: 우선주 종목 수", ctx["n_pref"]))
        rows.append(("제외: 스팩 종목 수(이름 아는 것)", ctx["n_spac"]))
    else:
        rows.append(("±80% 이상 일간 수익(오류로 보고 0 처리)", ctx["nbad"]))
    vr = ret_main.std() / ctx["bench"].reindex(ret_main.index).std()
    rows.append((f"변동성 ÷ {ctx['bench_name']} 변동성 (D 전략)", round(float(vr), 3)))
    # 극단일 5개씩: 그날 가장 크게 기여한 종목
    ext = []
    rb = sorted(W_main.keys())
    for dd in list(ret_main.nlargest(5).index) + list(ret_main.nsmallest(5).index):
        t = max([x for x in rb if x < dd], default=None)
        if t is None:
            continue
        w = W_main[t]
        if len(w):
            contrib = (w * r.loc[dd, w.index]).sort_values()
            top_code = contrib.abs().idxmax()
            ext.append(dict(날짜=dd.date(), 전략수익=ret_main.loc[dd], 지수수익=ctx["bench"].loc[dd],
                            최대기여종목=top_code, 그종목수익=r.loc[dd, top_code], 기여=contrib.loc[top_code]))
        else:
            ext.append(dict(날짜=dd.date(), 전략수익=ret_main.loc[dd], 지수수익=ctx["bench"].loc[dd]))
    pd.DataFrame(ext).to_csv(D.OUT / f"0_극단일_{tag}.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows, columns=["항목", "값"]).assign(시장=ctx["name"])


def run(ctx, tag):
    pp = S.prep(ctx)
    Ws = S.four_variants(ctx, pp, q=0.1)
    Ws["유니버스 동일가중"] = S.ew_weights(pp["uni"])
    res, rets = [], {}
    for k, W in Ws.items():
        bt = E.backtest(ctx["r"], ctx["rf_d"], W, cost=ctx["cost"], end=ctx["end"])
        rets[k] = bt["ret"]
        m = E.metrics(bt["ret"], ctx["rf_d"], ctx["bench"], bt["turn"], bt["trades"], name=k)
        m["평균 보유 종목"] = bt["n"].mean()
        m["현금 100% 달 비율"] = float((bt["n"] == 0).mean())
        res.append(m)
        print(tag, k, f"CAGR {m['연수익(CAGR)']:.3f} 샤프 {m['샤프']:.2f} MDD {m['최대낙폭']:.2f} 알파t {m['알파 t']:.2f}", flush=True)
    b = ctx["bench"].loc[rets["A 상대 모멘텀"].index]
    rets[ctx["bench_name"]] = b
    res.append(E.metrics(b, ctx["rf_d"], name=ctx["bench_name"]))
    # 롱숏 팩터
    sp, ic = E.spread_ic(pp["mom"], pp["fwd"], pp["uni"])
    f = []
    for lab, s in [("전체", slice(None)), ("앞 절반", slice(None, len(sp) // 2)), ("뒤 절반", slice(len(sp) // 2, None))]:
        x, y = sp.iloc[s], ic.iloc[s]
        f.append(dict(구간=lab, 시작=x.index[0].date(), 끝=x.index[-1].date(), 개월=len(x),
                      상위하위_월평균=x.mean(), 상위하위_t=E.nw_t(x)[1], 플러스달=float((x > 0).mean()),
                      IC평균=y.mean(), IC_t=E.nw_t(y)[1]))
    pd.DataFrame(f).to_csv(D.OUT / f"1_팩터_{tag}.csv", index=False, encoding="utf-8-sig")
    E.yearly(rets).to_csv(D.OUT / f"1_연도별_{tag}.csv", encoding="utf-8-sig")
    pd.to_pickle(dict(rets=rets, sp=sp, ic=ic), D.WORK / f"ret1_{tag}.pkl")
    chk = data_check(ctx, rets["D 듀얼(종목+시장)"], Ws["D 듀얼(종목+시장)"], tag)
    # 차트
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k, v in rets.items():
        ax.plot((1 + v).cumprod(), label=k, lw=2.2 if k.startswith("D") else 1.2,
                color="black" if k == ctx["bench_name"] else None, ls="--" if k == ctx["bench_name"] else "-")
    ax.set_yscale("log")
    ax.set_title(f"{ctx['name']} 듀얼 모멘텀 누적 수익 (비용 후, 로그 축)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(D.CHART / f"1_누적_{tag}.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(res).assign(시장=ctx["name"]), chk


if __name__ == "__main__":
    out, chks = [], []
    for tag, fn in [("KR", S.kr_ctx), ("US", S.us_ctx)]:
        ctx = fn()
        r, c = run(ctx, tag)
        out.append(r)
        chks.append(c)
    pd.concat(out).to_csv(D.OUT / "1_요약.csv", index=False, encoding="utf-8-sig")
    pd.concat(chks).to_csv(D.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
    print(pd.concat(out).to_string())
    print(pd.concat(chks).to_string())
