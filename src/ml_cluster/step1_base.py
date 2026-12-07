# -*- coding: utf-8 -*-
"""1단계 기본 실행(1-6 군집) — 가설에 적은 기본값 그대로(평균 연결·K 20)
A. 분산 포트폴리오: 월말 유니버스 전체를 ew(동일가중) / iv(역변동성) / cew(군집 동일가중, 평균 연결 K 20) / hrp 로 나눠 보유
   지표 + 동일가중 대비 알파 + 요인 회귀(LVOL 노출) + 유효 종목 수 + 가장 큰 군집의 위험 몫 + 데이터 검사(상·하위 5일, 지수 대비 변동성 배수)
B. 군집 안 중립화: 종목 신호 7개 + 1-4 후보 예측을 raw(날짜 평균만 뺌) / cl(군집 안 평균 뺌, 평균 연결 K 20) / sec(업종 안, 한국만)
   → 월 상위 10% 매수(버퍼 없음), 롱숏·월 IC. 1-4 후보는 버퍼 0.3 도
출력: results/1_배분.csv, 1_배분_연도별.csv, 1_군집위험몫.csv, 1_중립화.csv, 1_데이터검사.csv, work/ret1_*.pkl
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
ROWS_A, ROWS_B, YR, RC, DCHK = [], [], [], [], []

for name in ["KR", "US"]:
    mk = M.market(name)
    pp = L.dm_prep(mk, mk["C"].ffill())
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    ctB = C.cluster_table(mk, {}, tag="wm")
    ff = CB.factors(mk)
    # A 는 2003-05 부터(군집 표가 있는 첫 리밸런싱 = 지수 이력 300일 이후)
    pp["uni"] = {t: u for t, u in pp["uni"].items() if t in ctA}
    ew_base = L.ew_uni(mk, pp)["ret"]
    p(f"=== {name} A: 리밸런싱 {len(pp['uni'])}개 월 {min(pp['uni']).date()} ~ {max(pp['uni']).date()}")
    rows, rets, Ws = C.run_alloc(mk, pp, ["ew", "iv", "cew", "hrp"], ctA, ew_base, k=20, method="average", ff=ff)
    ROWS_A += rows
    pd.to_pickle(rets, C.WORK / f"ret1_{name}.pkl")
    yr = E.yearly(rets)
    yr["시장"] = name
    YR.append(yr)
    # 데이터 검사: 상·하위 5일, 지수 대비 변동성 배수
    bv = mk["bench"].reindex(rets["ew"].index).std()
    for nm, r in rets.items():
        DCHK.append({"시장": name, "설정": nm, "상위 5일": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nlargest(5).items()),
                     "하위 5일": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nsmallest(5).items()),
                     "지수 대비 변동성 배수": r.std() / bv})
        rc = C.risk_contrib_by_cluster(mk, Ws[nm], ctA, k=20)
        RC.append({"시장": name, "설정": nm, "가장 큰 군집 위험 몫 평균": rc["최대 군집 위험 몫"].mean(),
                   "예측 변동성 평균(연)": rc["예측 변동성(연)"].mean()})
        p(f"  {nm}: 상위일 {r.max():+.1%} 하위일 {r.min():+.1%} 변동성 배수 {r.std() / bv:.2f} "
          f"가장 큰 군집 위험 몫 {rc['최대 군집 위험 몫'].mean():.1%} 예측 변동성 {rc['예측 변동성(연)'].mean():.1%}")
    p(f"  A 끝 {time.time() - t0:.0f}초")

    # B
    df = K.frame(mk)
    mm = C.month_rows(df)
    pm = K.lgb_pred(name, K.LGB_MKT[name])
    mm = mm.merge(pm[["d", "code", "p"]].rename(columns={"p": "lgb"}), on=["d", "code"], how="left")
    ew = CB.ew_ret(mk, mm["d"].min())
    sec = C.kr_sector() if name == "KR" else None
    sigs = dict(C.SIGS)
    sigs["lgb14"] = ("lgb", 1)
    for sname, (col, sgn) in sigs.items():
        mm["_s"] = sgn * mm[col]
        kinds = ["raw", "cl"] + (["sec"] if name == "KR" else [])
        preds = {}
        for kd in kinds:
            v = C.neutralize(mm, "_s", ctB, kd, k=20, method="average", sector=sec)
            preds[f"{sname}_{kd}"] = C.pr_from(df, mm, v)
        bfs = (None, 0.3) if sname == "lgb14" else (None,)
        K.run_strats(mk, preds, ew, ROWS_B, buffers=bfs)
    p(f"  B 끝 {time.time() - t0:.0f}초")

pd.DataFrame(ROWS_A).to_csv(C.OUT / "1_배분.csv", index=False, encoding="utf-8-sig")
pd.concat(YR).to_csv(C.OUT / "1_배분_연도별.csv", encoding="utf-8-sig")
pd.DataFrame(RC).to_csv(C.OUT / "1_군집위험몫.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ROWS_B).to_csv(C.OUT / "1_중립화.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(C.OUT / "1_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
