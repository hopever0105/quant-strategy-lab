# -*- coding: utf-8 -*-
"""0단계(1-6 군집): 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 군집 표 캐시
① 유니버스 동일가중 연수익 재현(이전 한국 2.14%·미국 10.38%), 동일가중−지수 연수익 차·상관
② 지수 매수 후 보유 엔진 vs 직접 ③ 1,000만 원 매수 비용 엔진 vs 직접 ④ 수정주가 보정 건수(한국 4,088)
⑤ 데이터 검사: 유니버스 안 가격제한폭 초과(한국)·±50% 초과(미국), 종목 일간 수익 상·하위 5, 표본 수
⑥ 1-4 LightGBM 후보 재현(한국 19.01%·t 5.78, 미국 13.46%·1.76)
⑦ 수익 창 하루 늦춤 확인(창 마지막 날 = 리밸런싱 전날), HRP 손계산 점검(서로 독립인 두 자산 분산 1·4 → 0.8·0.2,
   네 자산 두 묶음 예), 군집 표 캐시(월말 = A, 월 마지막 주간 표본일 = B) 와 군집 크기·연속 달 군집 일치도(조정 랜드 지수)
⑧ 업종 표(한국) 범위: 월말 표본 중 업종 있는 비율(상장 유지 vs 상장폐지 종목)
출력: results/0_*.csv, work/cl_*.pkl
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
CHK, DCHK, CLS = [], [], []


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


# HRP 손계산
cov = np.diag([1.0, 4.0])
w = C.hrp_weights(cov, [0, 1]).sort_index().values
CHK.append({"시장": "공통", "점검": "HRP 독립 두 자산(분산 1·4) 비중", "이번": f"{w[0]:.4f} / {w[1]:.4f}", "기준": "0.8 / 0.2",
            "통과": abs(w[0] - 0.8) < 1e-9})
# 네 자산: (0,1) 상관 0.9 분산 1, (2,3) 상관 0.9 분산 1, 묶음 사이 0 → 0.25 씩
c4 = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1]], dtype=float)
w4 = C.hrp_weights(c4, [0, 1, 2, 3]).sort_index().values
CHK.append({"시장": "공통", "점검": "HRP 대칭 네 자산 비중", "이번": " / ".join(f"{x:.3f}" for x in w4), "기준": "0.25 씩",
            "통과": np.allclose(w4, 0.25)})
# 세 자산: 0·1 상관 0.9, 2 독립, 분산 모두 1, 잎 순서 [0,1,2] → 첫 이분 [0] vs [1,2]
p(f"HRP 점검 {w} {w4}")

for name in ["KR", "US"]:
    mk = M.market(name)
    p(f"=== {name}: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 수정주가 보정 {mk.get('n_breaks')}")
    pp = L.dm_prep(mk, mk["C"].ffill())
    ew = L.ew_uni(mk, pp)["ret"]
    b = mk["bench"].reindex(ew.index).fillna(0)
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    prev = 0.0214 if name == "KR" else 0.1038
    CHK.append({"시장": name, "점검": f"유니버스 동일가중 연수익(이전 {prev:.2%})", "이번": round(cagr(ew), 4), "기준": prev,
                "통과": abs(cagr(ew) - prev) < 0.00015})
    CHK.append({"시장": name, "점검": f"동일가중 − {mk['bench_name']} 연수익 차 평균 / 상관", "이번": round((ye - yb).mean(), 4),
                "기준": round(ye.corr(yb), 2), "통과": ye.corr(yb) > 0.7})
    R2 = pd.DataFrame({"IDX": mk["bench"]}).astype("float64")
    st = R2.index[R2.index >= mk["U"].index[0]][0]
    res = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=0.0)
    direct = cagr(mk["bench"].loc[st:].iloc[1:])
    CHK.append({"시장": name, "점검": f"{mk['bench_name']} 매수 후 보유 엔진 vs 직접", "이번": round(cagr(res["ret"]), 4),
                "기준": round(direct, 4), "통과": abs(cagr(res["ret"]) - direct) < 0.00005})
    c = mk["cost"]
    res2 = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=c)
    eng_won = ((1 + res["ret"].iloc[0]) - (1 + res2["ret"].iloc[0])) / (1 + res["ret"].iloc[0]) * 1e7
    CHK.append({"시장": name, "점검": "1,000만 원 매수 비용(원) 엔진 vs 직접", "이번": round(eng_won), "기준": round(1e7 * c),
                "통과": abs(eng_won - 1e7 * c) < 1})
    if name == "KR":
        CHK.append({"시장": name, "점검": "수정주가 보정 건수(이전 4,088)", "이번": mk["n_breaks"], "기준": 4088, "통과": mk["n_breaks"] == 4088})

    # 데이터 검사
    U = mk["U"]
    Rv = mk["R"].reindex(U.index).where(U)
    if name == "KR":
        lim = pd.Series(np.where(U.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=U.index)
        DCHK.append({"시장": name, "항목": "유니버스 안 가격제한폭 초과(+0.5%p 여유)", "값": int((Rv.abs().gt(lim + 0.005, axis=0)).sum().sum())})
    else:
        DCHK.append({"시장": name, "항목": "유니버스 안 하루 ±50% 초과", "값": int((Rv.abs() > 0.5).sum().sum())})
    s = Rv.stack()
    DCHK.append({"시장": name, "항목": "종목 일간 수익 상위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nlargest(5).items())})
    DCHK.append({"시장": name, "항목": "종목 일간 수익 하위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nsmallest(5).items())})

    # ⑥ 1-4 후보 재현
    df = K.frame(mk)
    DCHK.append({"시장": name, "항목": "주간 표본 수 / 날짜 수 / 종목 수", "값": f"{len(df):,} / {df['d'].nunique():,} / {df['code'].nunique():,}"})
    pm = K.lgb_pred(name, K.LGB_MKT[name])
    mm0 = CB.month_points(pm)
    ewm = CB.ew_ret(mk, mm0["d"].min())
    met, _, _, _ = T.strat(mk, pm, ewm, "1-4 후보 재현", buffer=0.3)
    prev = {"KR": (0.1901, 5.78), "US": (0.1346, 1.76)}[name]
    ok = abs(met["연수익(CAGR)"] - prev[0]) < 0.0006 and abs(met["동일가중 대비 t"] - prev[1]) < 0.006
    CHK.append({"시장": name, "점검": "1-4 LightGBM 후보 재현 연수익 / t", "이번": f"{met['연수익(CAGR)']:.4f} / {met['동일가중 대비 t']:.2f}",
                "기준": f"{prev[0]} / {prev[1]}", "통과": ok})
    p(f"  1-4 후보 재현: 연 {met['연수익(CAGR)']:.4f} t {met['동일가중 대비 t']:.2f} → {'통과' if ok else '실패'}")

    # ⑦ 창 늦춤
    t = pp["rebal"][150]
    X, okc, sd = C.window(mk, t, list(pp["uni"][t]))
    i = mk["C"].index.get_loc(t)
    last = mk["C"].index[i - 1]
    # 창 직접 다시 계산: 마지막 행이 전날인지 = 전날 수익이 창 안 마지막 줄과 같은지
    rw = mk["R"].iloc[i - 1][okc].astype("float64")
    mu = mk["R"].iloc[i - 252:i][okc].astype("float64").where(mk["C"].iloc[i - 252:i][okc].notna()).mean()
    diff = np.nanmax(np.abs((rw - mu).fillna(0).values - X[-1]))
    CHK.append({"시장": name, "점검": f"수익 창 마지막 줄 = 리밸런싱 전날({last.date()}) 수익(최대 차)", "이번": float(f"{diff:.2e}"), "기준": 0,
                "통과": diff < 1e-6, "비고": f"리밸런싱 {t.date()}, 창 종목 {len(okc)}/{len(pp['uni'][t])}"})
    p(f"  창 늦춤 점검 최대 차 {diff:.2e}")

    # 군집 표
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    mm = C.month_rows(df)
    uniB = {d: list(g["code"]) for d, g in mm.groupby("d")}
    ctB = C.cluster_table(mk, uniB, tag="wm")
    for tag, ct, uni in [("A 월말", ctA, pp["uni"]), ("B 월 마지막 주간 표본일", ctB, uniB)]:
        dts = sorted(ct)
        cover = np.mean([len(ct[d]) / len(uni[d]) for d in dts])
        DCHK.append({"시장": name, "항목": f"군집 표 {tag}: 날짜 수 / 첫날 / 창 충분 종목 비율", "값": f"{len(dts)} / {dts[0].date()} / {cover:.1%}"})
        for k in (5, 10, 20, 40):
            col = f"av{k}"
            sizes = [ct[d][col].value_counts() for d in dts]
            big = np.mean([s.max() / s.sum() for s in sizes])
            single = np.mean([(s == 1).sum() for s in sizes])
            ncl = np.mean([len(s) for s in sizes])
            ari = [adjusted_rand_score(ct[a][col].reindex(ct[a].index.intersection(ct[b2].index)),
                                       ct[b2][col].reindex(ct[a].index.intersection(ct[b2].index))) for a, b2 in zip(dts[:-1], dts[1:])]
            CLS.append({"시장": name, "표": tag, "K": k, "군집 수 평균": ncl, "가장 큰 군집 몫": big, "종목 1개 군집 수": single,
                        "연속 달 조정 랜드 지수": np.mean(ari)})
            p(f"  {tag} K{k}: 군집 {ncl:.1f} 가장 큰 몫 {big:.1%} 1개 군집 {single:.1f} 연속 달 ARI {np.mean(ari):.3f}")
        ac = pd.Series({d: ct[d]["avg_corr"].mean() for d in dts})
        DCHK.append({"시장": name, "항목": f"군집 표 {tag}: 종목 평균 상관(창) 최소/중앙/최대(날짜)",
                     "값": f"{ac.min():.3f}({ac.idxmin().date()}) / {ac.median():.3f} / {ac.max():.3f}({ac.idxmax().date()})"})
        if tag.startswith("A"):
            ac.to_csv(C.OUT / f"0_평균상관_{name}.csv", encoding="utf-8-sig")

    # ⑧ 업종
    if name == "KR":
        sec = C.kr_sector()
        alive = set(mk["C"].columns[mk["C"].iloc[-5:].notna().any()])
        mm["has_sec"] = mm["code"].map(sec).notna()
        mm["alive"] = mm["code"].isin(alive)
        a1 = mm.loc[mm["alive"], "has_sec"].mean()
        a2 = mm.loc[~mm["alive"], "has_sec"].mean()
        DCHK.append({"시장": name, "항목": "업종 표: 업종 수 / 월말 표본 중 업종 있는 비율(상장 유지 / 상장폐지·거래 끝)",
                     "값": f"{sec.nunique()} / {a1:.1%} / {a2:.1%}"})
        p(f"  업종 {sec.nunique()}개, 업종 있는 비율 상장 유지 {a1:.1%} / 끝난 종목 {a2:.1%}")
    for r in CHK:
        if r["시장"] == name:
            p(f"  [점검] {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")
    for r in DCHK:
        if r["시장"] == name:
            p(f"  [데이터] {r['항목']}: {r['값']}")
    p(f"  {time.time() - t0:.0f}초")

pd.DataFrame(CHK).to_csv(C.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(C.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(CLS).to_csv(C.OUT / "0_군집구조.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
