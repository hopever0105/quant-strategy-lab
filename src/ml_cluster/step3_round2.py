# -*- coding: utf-8 -*-
"""3단계 보완 2(1-6 군집) — 보완 1 결과를 보고 떠올린 보완점 전부
A. 배분
 ① 군집이 역변동성 위에 더하는 것이 있나: HRP 잔차+와드 − 역변동성, HRP 잔차+와드 − 동일가중 월수익 차 평균·t (L.diff_test)
 ② 외톨이 제외 규칙(군집에서 나온 가장 단순한 규칙): 종목 평균 상관 하위 10%·20% 를 빼고 동일가중·역변동성·HRP 잔차+와드
 ③ HRP 잔차+와드 주변값: 수익 창 126일, 공분산 줄임(대각 쪽 50%), 하루 늦춰 체결(리밸런싱 다음 날 비중)
B. 신호
 ④ '평균 상관 높음'이 다른 특징으로 설명되나: 날짜별 횡단면 회귀로 평균 상관 순위를 베타·60일 변동성·잔차 변동성·20일 거래대금·비유동성·
    12-1 모멘텀(+ 한국 시가총액)에 회귀한 잔차를 신호로(hicorr_res). 특징과의 순위 상관도 기록. 하위 10%·20% 만 쇼트한 효과(상위 − 하위 분해)
 ⑤ 위약: 5일 반전 원 상관 와드 K 20 중립화에서 군집 번호를 날짜 안에서 섞음(크기 유지) 20번 → IC t·롱숏 t 분포. 진짜보다 큰 비율
 ⑥ 외톨이 제외가 매수 신호에 도움 되나: 1-4 후보(+버퍼)·52주 고점(+버퍼)에서 평균 상관 하위 10% 를 후보에서 뺌
 ⑦ 1-4 후보 + 평균 상관 높음 순위 평균(가중 0.8/0.2) — 새 신호가 1-4 위에 더하는 것
 ⑧ 5일 반전 원 상관 와드 K 10·40 주변값
출력: results/3_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import cl_lib as C

sys.stdout.reconfigure(encoding="utf-8")
T, K, M, E, L, D, CB = C.T, C.K, C.M, C.E, C.L, C.D, C.CB
p = C.p
t0 = time.time()
ROWS_A, DIFF, ROWS_B, CORR, PLAC = [], [], [], [], []

for name in ["KR", "US"]:
    mk = M.market(name)
    pp = L.dm_prep(mk, mk["C"].ffill())
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    pp["uni"] = {t: u for t, u in pp["uni"].items() if t in ctA}
    ff = CB.factors(mk)
    ew_base = L.ew_uni(mk, pp)["ret"]

    # ① 차이 검정
    rows, rets, _ = C.run_alloc(mk, pp, ["ew", "iv", "hrp_wr"], ctA, ew_base, ff=ff)
    ROWS_A += rows
    for a, b in [("hrp_wr", "iv"), ("hrp_wr", "ew"), ("iv", "ew")]:
        m_, t_ = L.diff_test(rets[a], rets[b])
        DIFF.append({"시장": name, "비교": f"{a} − {b}", "연 차이": m_, "t": t_})
        p(f"  차이 {name} {a} − {b}: 연 {m_:+.2%} t {t_:.2f}")
    # 변동성 차이(월 수익 표준편차 비)
    for a in ["iv", "hrp_wr"]:
        DIFF.append({"시장": name, "비교": f"{a} 변동성 / 동일가중 변동성", "연 차이": rets[a].std() / rets["ew"].std(), "t": np.nan})
    pd.to_pickle(rets, C.WORK / f"ret3_{name}.pkl")
    # ② 외톨이 제외
    for q in (0.1, 0.2):
        rows, _, _ = C.run_alloc(mk, pp, ["ew", "iv", "hrp_wr"], ctA, ew_base, ff=ff, excl=q, ctab_excl=ctA, tagp=f"외톨이{int(q * 100)}%제외_")
        ROWS_A += rows
    # ③ 주변값
    rows, _, _ = C.run_alloc(mk, pp, ["hrp_wr"], ctA, ew_base, ff=ff, n=126, tagp="창126_")
    ROWS_A += rows
    rows, _, _ = C.run_alloc(mk, pp, ["hrp_wr"], ctA, ew_base, ff=ff, shrink=0.5, tagp="공분산줄임_")
    ROWS_A += rows
    rows, _, _ = C.run_alloc(mk, pp, ["iv", "hrp_wr"], ctA, ew_base, ff=ff, lag_days=1, tagp="하루늦춤_")
    ROWS_A += rows
    pd.DataFrame(ROWS_A).to_csv(C.OUT / "3_배분.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(DIFF).to_csv(C.OUT / "3_차이검정.csv", index=False, encoding="utf-8-sig")
    p(f"  A 끝 {time.time() - t0:.0f}초")

    # B
    df = K.frame(mk)
    mm = C.month_rows(df)
    ctB = C.cluster_table(mk, {}, tag="wm")
    ctW = C.cluster_table(mk, {}, tag="wm_wa")
    pm = K.lgb_pred(name, K.LGB_MKT[name])
    mm = mm.merge(pm[["d", "code", "p"]].rename(columns={"p": "lgb"}), on=["d", "code"], how="left")
    ac = pd.concat([ctB[d][["avg_corr"]].assign(d=d) for d in ctB]).reset_index()
    mm = mm.merge(ac, on=["d", "code"], how="left")
    mm["acorr"] = mm.groupby("d")["avg_corr"].rank(pct=True)
    ew = CB.ew_ret(mk, mm["d"].min())

    # ④ 평균 상관 설명
    ctrl = ["beta", "vol60", "ivol", "liq20", "amihud", "mom12_1"] + (["mcap"] if name == "KR" else [])
    for c in ctrl:
        rc = mm.groupby("d").apply(lambda g: g["acorr"].corr(g[c], method="spearman")).mean()
        CORR.append({"시장": name, "특징": c, "평균 상관 순위와의 순위 상관(날짜 평균)": rc})
    p(f"  평균 상관과 특징 순위 상관: " + ", ".join(f"{r['특징']} {r['평균 상관 순위와의 순위 상관(날짜 평균)']:+.2f}" for r in CORR if r["시장"] == name))
    res = np.full(len(mm), np.nan)
    for d, g in mm.groupby("d"):
        Xc = g[ctrl].fillna(0.5).values - 0.5
        Xc = np.column_stack([np.ones(len(g)), Xc])
        y = g["acorr"].values
        ok = np.isfinite(y)
        beta_, *_ = np.linalg.lstsq(Xc[ok], y[ok], rcond=None)
        r_ = np.full(len(g), np.nan)
        r_[ok] = y[ok] - Xc[ok] @ beta_
        res[mm.index.get_indexer(g.index)] = r_
    mm["acorr_res"] = res
    mm["_s"] = mm["acorr"]
    preds = {"hicorr_raw": C.pr_from(df, mm, C.neutralize(mm, "_s", None, "raw"))}
    mm["_s"] = mm["acorr_res"]
    preds["hicorr_res"] = C.pr_from(df, mm, C.neutralize(mm, "_s", None, "raw"))
    K.run_strats(mk, preds, ew, ROWS_B)
    # 분해: 상위 10% − 동일가중, 동일가중 − 하위 10% (월, 비용 전)
    for tag, col in [("hicorr_raw", "acorr"), ("hicorr_res", "acorr_res")]:
        x = mm[["d", "ret", col]].dropna()
        x["q"] = x.groupby("d")[col].rank(pct=True)
        g = x.groupby("d")
        top = g.apply(lambda z: z.loc[z["q"] > 0.9, "ret"].mean())
        bot = g.apply(lambda z: z.loc[z["q"] <= 0.1, "ret"].mean())
        b20 = g.apply(lambda z: z.loc[z["q"] <= 0.2, "ret"].mean())
        allm = g["ret"].mean()
        for lab, s in [("상위10% − 전체", top - allm), ("전체 − 하위10%", allm - bot), ("전체 − 하위20%", allm - b20)]:
            mu_, tt_ = E.nw_t(s.dropna())
            ROWS_B.append({"시장": name, "설정": f"{tag} 분해 {lab}", "롱숏 월(비용 전)": mu_, "롱숏 t": tt_, "주의": "다음 21일 수익(겹치지 않는 월말), 비용 전"})
            p(f"  분해 {name} {tag} {lab}: 월 {mu_:+.2%} t {tt_:.2f}")

    # ⑤ 위약: 군집 번호를 날짜 안에서 섞음
    mm["_s"] = -mm["r5"]
    real = C.neutralize(mm, "_s", ctW, "cl", k=20, method="ward")
    met, _, _, _ = T.strat(mk, C.pr_from(df, mm, real), ew, "rev5_wa20 진짜")
    PLAC.append({"시장": name, "시드": "진짜", "월 IC t": met["월 IC t"], "롱숏 t": met["롱숏 t"], "롱숏 월": met["롱숏 월(비용 전)"]})
    for s in range(20):
        rng = np.random.default_rng(s)
        sh = {}
        for d, tb in ctW.items():
            tb2 = tb.copy()
            tb2["wa20"] = rng.permutation(tb2["wa20"].values)
            sh[d] = tb2
        v = C.neutralize(mm, "_s", sh, "cl", k=20, method="ward")
        met, _, _, _ = T.strat(mk, C.pr_from(df, mm, v), ew, f"위약 {s}")
        PLAC.append({"시장": name, "시드": s, "월 IC t": met["월 IC t"], "롱숏 t": met["롱숏 t"], "롱숏 월": met["롱숏 월(비용 전)"]})
    pl = pd.DataFrame([r for r in PLAC if r["시장"] == name])
    rl = pl.iloc[0]
    pz = pl.iloc[1:]
    p(f"  위약 {name}: 진짜 IC t {rl['월 IC t']:.2f} 롱숏 t {rl['롱숏 t']:.2f} / 위약 IC t 평균 {pz['월 IC t'].mean():.2f} 최대 {pz['월 IC t'].max():.2f}, "
      f"롱숏 t 평균 {pz['롱숏 t'].mean():.2f} 최대 {pz['롱숏 t'].max():.2f}, 진짜보다 큰 비율 IC {(pz['월 IC t'] >= rl['월 IC t']).mean():.0%} 롱숏 {(pz['롱숏 t'] >= rl['롱숏 t']).mean():.0%}")
    pd.DataFrame(PLAC).to_csv(C.OUT / "3_위약.csv", index=False, encoding="utf-8-sig")

    # ⑥ 외톨이 제외 + 매수 신호, ⑦ 1-4 + 평균 상관, ⑧ 반전 주변값
    lone = mm["acorr"] <= 0.1
    preds = {}
    for sname, col, sgn in [("lgb14", "lgb", 1), ("hi52", "hi52", 1)]:
        mm["_s"] = sgn * mm[col]
        v = C.neutralize(mm, "_s", None, "raw")
        preds[f"{sname}_raw"] = C.pr_from(df, mm, v)
        preds[f"{sname}_외톨이제외"] = C.pr_from(df, mm, np.where(lone, np.nan, v))
    rl_ = mm.groupby("d")["lgb"].rank(pct=True)
    preds["lgb14_0.8+hicorr_0.2"] = C.pr_from(df, mm, 0.8 * rl_ + 0.2 * mm["acorr"] - 0.5)
    K.run_strats(mk, preds, ew, ROWS_B, buffers=(None, 0.3))
    preds = {}
    mm["_s"] = -mm["r5"]
    for k in (10, 40):
        preds[f"rev5_wa{k}"] = C.pr_from(df, mm, C.neutralize(mm, "_s", ctW, "cl", k=k, method="ward"))
    K.run_strats(mk, preds, ew, ROWS_B)
    pd.DataFrame(ROWS_B).to_csv(C.OUT / "3_신호.csv", index=False, encoding="utf-8-sig")
    p(f"  B 끝 {time.time() - t0:.0f}초")

pd.DataFrame(ROWS_A).to_csv(C.OUT / "3_배분.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DIFF).to_csv(C.OUT / "3_차이검정.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ROWS_B).to_csv(C.OUT / "3_신호.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CORR).to_csv(C.OUT / "3_평균상관_특징상관.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(PLAC).to_csv(C.OUT / "3_위약.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
