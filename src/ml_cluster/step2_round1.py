# -*- coding: utf-8 -*-
"""2단계 보완 1(1-6 군집) — 기본 실행을 보고 떠올린 보완점 전부 반영
① 군집 방식 고치기: 평균 연결이 한 덩어리 + 외톨이로 갈림 → 와드 연결(원 상관) / 와드 연결(시장 뺀 잔차 상관, 동일가중 시장에 회귀한 잔차) /
   평균 연결(잔차 상관). 각 표의 군집 크기·연속 달 일치도 기록
② 외톨이 진단: 평균 연결 K 20 에서 크기 1~2 군집 종목의 다음 21일 수익 순위·12개월 안 거래 종료(상장폐지 등) 비율 vs 나머지,
   종목 평균 상관(avg_corr) 10분위별 다음 21일 수익 순위 → '다른 종목과 같이 안 움직이는 종목'이 부실한지
③ 배분: 새 군집으로 군집 동일가중(cew)·군집 몫 같게·안은 역변동성(civ)·군집 역분산 몫(crp), K 10·20 /
   HRP 연결 방식(단일 = 원 논문, 와드, 잔차+와드) / 역변동성·HRP 비용 2배
④ 중립화: 와드(잔차) K 10·20·40, 와드(원 상관) K 20, 군집 안 표준화(clz), 신호 8개 + 새 신호 '종목 평균 상관 높음'(hicorr)
   새 신호 가설(결과 보기 전, 13:23): 다른 종목과 상관이 낮은 종목은 거래가 뜸하거나 개별 악재가 많은 부실 종목이라 다음 달 수익이 낮다 → 평균 상관 높은 쪽 매수
출력: results/2_*.csv, work/cl_*_{me,wm}_{wa,wr}.pkl
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import cl_lib as C

sys.stdout.reconfigure(encoding="utf-8")
T, K, M, E, L, D, CB = C.T, C.K, C.M, C.E, C.L, C.D, C.CB
p = C.p
t0 = time.time()
STRUCT, ROWS_A, ROWS_B, OUTL, DEC = [], [], [], [], []


def struct(name, tag, ct, cols):
    dts = sorted(ct)
    for col in cols:
        sizes = [ct[d][col].value_counts() for d in dts]
        common = [ct[a].index.intersection(ct[b].index) for a, b in zip(dts[:-1], dts[1:])]
        ari = [adjusted_rand_score(ct[a][col].reindex(ix), ct[b][col].reindex(ix)) for (a, b), ix in zip(zip(dts[:-1], dts[1:]), common)]
        r = {"시장": name, "표": tag, "열": col, "가장 큰 군집 몫": np.mean([s.max() / s.sum() for s in sizes]),
             "종목 1~2개 군집 수": np.mean([(s <= 2).sum() for s in sizes]), "군집 크기 중앙값": np.mean([s.median() for s in sizes]),
             "연속 달 조정 랜드 지수": np.mean(ari)}
        STRUCT.append(r)
        p(f"  구조 {name} {tag} {col}: 큰 몫 {r['가장 큰 군집 몫']:.1%} 1~2개 군집 {r['종목 1~2개 군집 수']:.1f} "
          f"크기 중앙 {r['군집 크기 중앙값']:.0f} ARI {r['연속 달 조정 랜드 지수']:.3f}")


for name in ["KR", "US"]:
    mk = M.market(name)
    pp = L.dm_prep(mk, mk["C"].ffill())
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    pp["uni"] = {t: u for t, u in pp["uni"].items() if t in ctA}
    df = K.frame(mk)
    mm = C.month_rows(df)
    uniB = {d: list(g["code"]) for d, g in mm.groupby("d")}
    ctB = C.cluster_table(mk, uniB, tag="wm")
    # ① 새 군집 표
    tabs = {}
    for tg, meth, rs in [("wa", ("ward",), 0), ("wr", ("ward", "average"), 1)]:
        tabs[("A", tg)] = C.cluster_table(mk, pp["uni"], methods=meth, resid=rs, tag=f"me_{tg}")
        tabs[("B", tg)] = C.cluster_table(mk, uniB, methods=meth, resid=rs, tag=f"wm_{tg}")
    struct(name, "A 원 상관 와드", tabs[("A", "wa")], ["wa10", "wa20", "wa40"])
    struct(name, "A 잔차 상관 와드", tabs[("A", "wr")], ["wa10", "wa20", "wa40"])
    struct(name, "A 잔차 상관 평균 연결", tabs[("A", "wr")], ["av20"])
    p(f"  군집 표 끝 {time.time() - t0:.0f}초")

    # ② 외톨이 진단(B 표, 평균 연결 K 20)
    last = mk["C"].apply(lambda s: s.last_valid_index())
    dend = mk["C"].index[-1]
    rows = []
    for d, g in mm.groupby("d"):
        if d not in ctB:
            continue
        ct = ctB[d]
        sz = ct["av20"].map(ct["av20"].value_counts())
        x = g.set_index("code")[["rk", "ret"]].copy()
        x["lone"] = (sz.reindex(x.index) <= 2).values
        x["avg_corr"] = ct["avg_corr"].reindex(x.index).values
        lt = last.reindex(x.index)
        x["end12"] = ((lt < d + pd.Timedelta(days=365)) & (lt < dend - pd.Timedelta(days=30))).values
        x["d"] = d
        rows.append(x)
    X = pd.concat(rows)
    p(f"  외톨이 진단 표본 {len(X):,}, 평균 상관 없는 표본(군집 표에 없는 종목) {X['avg_corr'].isna().sum():,} → 뺌")
    X = X[X["avg_corr"].notna()]
    for lone, gg in X.groupby("lone"):
        OUTL.append({"시장": name, "구분": "외톨이(크기 1~2 군집)" if lone else "나머지", "표본": len(gg),
                     "다음 21일 수익 순위 평균": gg["rk"].mean(), "다음 21일 수익 평균": gg["ret"].mean(),
                     "다음 21일 수익 중앙값": gg["ret"].median(), "12개월 안 거래 종료 비율": gg["end12"].mean(),
                     "종목 평균 상관 평균": gg["avg_corr"].mean()})
    X["cdec"] = X.groupby("d")["avg_corr"].rank(pct=True).mul(10).clip(upper=9.999).astype(int)
    dd = X.groupby("cdec").agg(rk=("rk", "mean"), ret=("ret", "mean"), end12=("end12", "mean"), n=("rk", "size"))
    dd["시장"] = name
    DEC.append(dd.reset_index())
    for r in OUTL[-2:]:
        p(f"  외톨이 진단 {name} {r['구분']}: 표본 {r['표본']:,} 순위 {r['다음 21일 수익 순위 평균']:.3f} "
          f"수익 평균 {r['다음 21일 수익 평균']:+.2%} 중앙 {r['다음 21일 수익 중앙값']:+.2%} 12개월 안 종료 {r['12개월 안 거래 종료 비율']:.2%}")
    p("  평균 상관 10분위(낮음→높음) 순위: " + " ".join(f"{v:.3f}" for v in dd["rk"]) + " / 종료 비율: " + " ".join(f"{v:.1%}" for v in dd["end12"]))

    # ③ 배분
    ff = CB.factors(mk)
    ew_base = L.ew_uni(mk, pp)["ret"]
    for tg, meth, lab in [("wa", "ward", "원와드"), ("wr", "ward", "잔차와드"), ("wr", "average", "잔차평균")]:
        for k in (10, 20):
            r_, _, _ = C.run_alloc(mk, pp, ["cew", "civ", "crp"], tabs[("A", tg)], ew_base, k=k, method=meth,
                                   tagp=f"{lab}K{k}_", ff=ff)
            ROWS_A.extend(r_)
    r_, _, _ = C.run_alloc(mk, pp, ["hrp_wa", "hrp_wr"], ctA, ew_base, ff=ff)
    ROWS_A.extend(r_)
    r_, _, _ = C.run_alloc(mk, pp, ["iv", "hrp"], ctA, ew_base, cost_mult=2.0, tagp="비용2배_", ff=ff)
    ROWS_A.extend(r_)
    pd.DataFrame(ROWS_A).to_csv(C.OUT / "2_배분.csv", index=False, encoding="utf-8-sig")
    p(f"  A 끝 {time.time() - t0:.0f}초")

    # ④ 중립화
    pm = K.lgb_pred(name, K.LGB_MKT[name])
    mm = mm.merge(pm[["d", "code", "p"]].rename(columns={"p": "lgb"}), on=["d", "code"], how="left")
    mm["acorr"] = C.cluster_of(mm, {d: ctB[d][["avg_corr"]].rename(columns={"avg_corr": "av20"}) for d in ctB}, k=20, method="average")
    mm["acorr"] = mm.groupby("d")["acorr"].rank(pct=True)
    ew = CB.ew_ret(mk, mm["d"].min())
    sigs = dict(C.SIGS)
    sigs["lgb14"] = ("lgb", 1)
    sigs["hicorr"] = ("acorr", 1)
    vers = [("wr10", "cl", tabs[("B", "wr")], 10, "ward"), ("wr20", "cl", tabs[("B", "wr")], 20, "ward"),
            ("wr40", "cl", tabs[("B", "wr")], 40, "ward"), ("wa20", "cl", tabs[("B", "wa")], 20, "ward"),
            ("wr20z", "clz", tabs[("B", "wr")], 20, "ward")]
    for sname, (col, sgn) in sigs.items():
        mm["_s"] = sgn * mm[col]
        preds = {}
        if sname == "hicorr":
            preds["hicorr_raw"] = C.pr_from(df, mm, C.neutralize(mm, "_s", None, "raw"))
        for vn, kd, ct, k, meth in vers:
            preds[f"{sname}_{vn}"] = C.pr_from(df, mm, C.neutralize(mm, "_s", ct, kd, k=k, method=meth))
        bfs = (None, 0.3) if sname in ("lgb14", "hi52", "mom12_1") else (None,)
        K.run_strats(mk, preds, ew, ROWS_B, buffers=bfs)
        pd.DataFrame(ROWS_B).to_csv(C.OUT / "2_중립화.csv", index=False, encoding="utf-8-sig")
    p(f"  B 끝 {time.time() - t0:.0f}초")

pd.DataFrame(STRUCT).to_csv(C.OUT / "2_군집구조.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(OUTL).to_csv(C.OUT / "2_외톨이진단.csv", index=False, encoding="utf-8-sig")
pd.concat(DEC).to_csv(C.OUT / "2_평균상관10분위.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ROWS_A).to_csv(C.OUT / "2_배분.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ROWS_B).to_csv(C.OUT / "2_중립화.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
