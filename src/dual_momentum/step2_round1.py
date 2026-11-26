# -*- coding: utf-8 -*-
"""2단계(보완 1회차): 기본 결과가 약하게 나온 이유를 스스로 묻고 확인

질문
 Q1 파라미터를 바꾸면? 형성 기간(3·6·9·12개월) × 최근 1개월 빼기(0·1) × 상위 비율(10·20·30%) × 유니버스 크기
 Q2 거래비용이 0·2배면?
 Q3 10분위로 나누면 수익이 단조로운가? (상위만 나쁜지, 양 끝이 다 나쁜지)
 Q4 모멘텀 크래시: 시장이 12개월 하락한 뒤 반등하는 달에 상위−하위가 크게 깨지는가?
 Q5 기간을 5~6년 블록으로 나누면 방향이 같은가?
출력: results/2_격자_<시장>.csv, 2_비용_<시장>.csv, 2_10분위_<시장>.csv, 2_크래시_<시장>.csv, 2_블록_<시장>.csv
"""
import sys

import numpy as np
import pandas as pd

import data as D
import engine as E
import setup as S

sys.stdout.reconfigure(encoding="utf-8")


def deciles(ctx, pp, score, nq=10):
    rows = []
    for t, u in pp["uni"].items():
        s = score.loc[t, u]
        f = pp["fwd"].loc[t, u]
        m = s.notna() & f.notna()
        s, f = s[m], f[m]
        if len(s) < nq * 5:
            continue
        qq = pd.qcut(s.rank(method="first"), nq, labels=False)
        g = f.groupby(qq).mean()
        g["EW"] = f.mean()
        g.name = t
        rows.append(g)
    return pd.DataFrame(rows)


def run(ctx, tag):
    sizes = [200, 500, 1000] if tag == "KR" else [500, 1000, 2000]
    grid = []
    base_pp = None
    for top in sizes:
        for lb in ([63, 126, 189, 252] if top == ctx["top"] else [252]):
            for sk in ([0, 21] if top == ctx["top"] else [21]):
                pp = S.prep(ctx, top=top, lookback=lb, skip=sk)
                if top == ctx["top"] and lb == 252 and sk == 21:
                    base_pp = pp
                ew = E.backtest(ctx["r"], ctx["rf_d"], S.ew_weights(pp["uni"]), cost=ctx["cost"], end=ctx["end"])["ret"]
                for q in ([0.1, 0.2, 0.3] if top == ctx["top"] else [0.1]):
                    Ws = S.four_variants(ctx, pp, q=q)
                    for k in ["A 상대 모멘텀", "D 듀얼(종목+시장)"]:
                        bt = E.backtest(ctx["r"], ctx["rf_d"], Ws[k], cost=ctx["cost"], end=ctx["end"])
                        m = E.metrics(bt["ret"], ctx["rf_d"], ew, bt["turn"], name=k)   # 비교 대상 = 같은 유니버스 동일가중
                        m.update(유니버스=top, 형성일=lb, 빼는일=sk, 상위비율=q)
                        grid.append(m)
                print(tag, top, lb, sk, flush=True)
    G = pd.DataFrame(grid)
    G = G.rename(columns={"알파(연)": "동일가중대비 알파(연)", "알파 t": "동일가중대비 알파 t"})
    G.to_csv(D.OUT / f"2_격자_{tag}.csv", index=False, encoding="utf-8-sig")

    pp = base_pp
    Ws = S.four_variants(ctx, pp, q=0.1)
    cost_rows = []
    for mult in [0, 1, 2]:
        for k in ["A 상대 모멘텀", "D 듀얼(종목+시장)"]:
            bt = E.backtest(ctx["r"], ctx["rf_d"], Ws[k], cost=ctx["cost"] * mult, end=ctx["end"])
            m = E.metrics(bt["ret"], ctx["rf_d"], ctx["bench"], bt["turn"], name=k)
            m["비용 배수"] = mult
            cost_rows.append(m)
    pd.DataFrame(cost_rows).to_csv(D.OUT / f"2_비용_{tag}.csv", index=False, encoding="utf-8-sig")

    dec = deciles(ctx, pp, pp["mom"])
    tab = pd.DataFrame({"월평균": dec.mean(), "연환산(단순×12)": dec.mean() * 12,
                        "EW대비 t": [E.nw_t(dec[c] - dec["EW"])[1] if c != "EW" else np.nan for c in dec.columns],
                        "월 변동성": dec.std()})
    tab.index = [f"{int(i) + 1}분위" if i != "EW" else "전체 동일가중" for i in tab.index]
    tab.to_csv(D.OUT / f"2_10분위_{tag}.csv", encoding="utf-8-sig")

    # 크래시: 시장 12개월 수익 < 0 인 상태에서 다음 달 시장 수익 상위
    sp = dec[9] - dec[0]
    mk = ctx["mkt12"].reindex(dec.index)
    pts = list(ctx["rebal"]) + [ctx["end"]]
    I = ctx["idx"].loc[pts]
    mf = (I.shift(-1) / I - 1).iloc[:-1].reindex(dec.index)
    st = pd.DataFrame({"상위−하위": sp, "상위−동일": dec[9] - dec["EW"], "시장12": mk, "다음달시장": mf})
    cr = []
    for lab, cond in [("전체", st.index == st.index),
                      ("약세(12개월<0)", st["시장12"] < 0),
                      ("약세 & 다음 달 시장 +5% 이상", (st["시장12"] < 0) & (st["다음달시장"] > 0.05)),
                      ("강세(12개월≥0)", st["시장12"] >= 0)]:
        x = st[cond]
        cr.append(dict(구간=lab, 개월=len(x), 상위하위_월평균=x["상위−하위"].mean(), t=E.nw_t(x["상위−하위"])[1],
                       상위동일_월평균=x["상위−동일"].mean(), t2=E.nw_t(x["상위−동일"])[1]))
    pd.DataFrame(cr).to_csv(D.OUT / f"2_크래시_{tag}.csv", index=False, encoding="utf-8-sig")
    worst = st.sort_values("상위−하위").head(8)
    worst.to_csv(D.OUT / f"2_최악달_{tag}.csv", encoding="utf-8-sig")

    bl = []
    yrs = st.index.year
    for a in range(2000, 2027, 6):
        x = st[(yrs >= a) & (yrs < a + 6)]
        if len(x) < 12:
            continue
        bl.append(dict(블록=f"{a}~{min(a + 5, 2026)}", 개월=len(x), 상위하위_월평균=x["상위−하위"].mean(),
                       t=E.nw_t(x["상위−하위"])[1], 상위동일_월평균=x["상위−동일"].mean(), t2=E.nw_t(x["상위−동일"])[1]))
    pd.DataFrame(bl).to_csv(D.OUT / f"2_블록_{tag}.csv", index=False, encoding="utf-8-sig")
    return G, tab, pd.DataFrame(cr), pd.DataFrame(bl)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for tag, fn in [("KR", S.kr_ctx), ("US", S.us_ctx)]:
        ctx = fn()
        G, tab, cr, bl = run(ctx, tag)
        cols = ["전략", "유니버스", "형성일", "빼는일", "상위비율", "연수익(CAGR)", "샤프", "최대낙폭", "동일가중대비 알파(연)", "동일가중대비 알파 t", "연 회전율(편도)"]
        print(G[cols].round(3).to_string())
        print(tab.round(4).to_string())
        print(cr.round(4).to_string())
        print(bl.round(4).to_string())
