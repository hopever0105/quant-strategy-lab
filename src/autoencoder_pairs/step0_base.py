# -*- coding: utf-8 -*-
"""
0단계(기본): 기준값 점검 + 원본 4-2 재현(DB 자료, 원본 규칙 그대로) + 같은 규칙을 상장폐지 포함 패널 자료로 + 데이터 검사
원본 규칙: 1·7월 시작, 형성 252·126일, 매매 126일, 짝 10칸, 신호 종가 체결(delay 0), 한 종목 한쪽 0.2%, 마지막 날 청산 비용 없음
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_lib as A

OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


GRID = [(e, s) for e in (2.0, 1.5) for s in (4.0, None)]
FORMS = (252, 126)

# ---------------------------------------------------------------- 1) 기준값 점검
P("== 기준값 점검 ==")
import data as DM
Dp = A.load_data("panel")
P(f"국내 수정주가 보정 {Dp['n_breaks']:,}건 (이전 항목 기록 4,088건)")
ks = DM.load_kospi()
ksr = ks.pct_change().dropna()
rows = []
ew_all = []
for y in range(2012, 2027):
    univ = [c for c in Dp["top"].get(y - 1, []) if c in Dp["ret"].columns]
    r = Dp["ret"].loc[str(y), univ].mean(axis=1)
    ew_all.append(r)
    k = ksr.loc[str(y)]
    rows.append(dict(연도=y, 유동성상위100동일가중=float((1 + r.fillna(0)).prod() - 1), 코스피=float((1 + k).prod() - 1)))
bt = pd.DataFrame(rows).set_index("연도")
bt["차이"] = bt.iloc[:, 0] - bt.iloc[:, 1]
ew_all = pd.concat(ew_all)
P(f"직전 해 거래대금 상위 100 동일가중 vs 코스피: 일수익 상관 {ew_all.corr(ksr.reindex(ew_all.index)):.3f}, 연수익 차이 평균 {bt['차이'].mean():+.1%}, "
  f"최대 {bt['차이'].max():+.1%}({bt['차이'].idxmax()}), 최소 {bt['차이'].min():+.1%}({bt['차이'].idxmin()})")
bt.to_csv(A.RES / "0_기준값_유니버스vs코스피.csv", encoding="utf-8-sig")
# 비용: 1,000만 원으로 짝 진입(매수 500만 + 공매도 500만) 후 청산, 가격 변화 0
zv = np.array([0.0, 2.5, 2.5, -0.1, 0.0, 0.0])
net, tl = A.sim(zv, np.zeros(6), np.zeros(6), 2.0, 4.0, cost=0.002, delay=0)
won = -net.sum() * 1e7
P(f"비용: 1,000만 원 짝 진입+청산 = 거래금액 2,000만 원 × 0.2% = 40,000원 / 엔진 {won:,.0f}원 → {'일치' if abs(won - 40000) < 0.5 else '불일치'}")
# 수익: 매수 다리 +1%, 공매도 다리 -1% 하루 -> 자금 1 기준 +1%
zv = np.array([0.0, -2.5, -2.5, -2.5, 0.5, 0.0])
ra = np.array([0, 0, 0.01, 0, 0, 0.0])
rb = np.array([0, 0, -0.01, 0, 0, 0.0])
net, tl = A.sim(zv, ra, rb, 2.0, 4.0, cost=0.0, delay=0)
P(f"수익: 매수 다리 +1%·공매도 다리 −1% 하루(자금 절반씩) = +1.00% / 엔진 {net.sum():.2%} → {'일치' if abs(net.sum() - 0.01) < 1e-12 else '불일치'}")
P("미국 기준값(SPY)은 이 항목이 한국 종목만 써서 해당 없음")

# ---------------------------------------------------------------- 2) 원본 재현 (DB)
P("\n== 원본 4-2 재현 (DB kor_price, 신호 종가 체결) ==")
Dd = A.load_data("db")
lat_db = {F: A.load_lat("db", F, 42, "aeorig")["lat"] for F in FORMS}
res_db, tr_db, pl_db = A.run(Dd, lat_db, forms=FORMS, grid=GRID)
orig_rule = pd.read_csv(os.path.join(os.environ.get("DL_RESULTS_HOME", "dl_results"), "추가4-2_페어_업종_공적분_파라미터_재무", "규칙비교.csv"), index_col=0)
orig_grid = pd.read_csv(os.path.join(os.environ.get("DL_RESULTS_HOME", "dl_results"), "추가4-2_페어_업종_공적분_파라미터_재무", "격자.csv"), index_col=0)
rows = []
for k, r in res_db.items():
    lab = A.label(k)
    st = A.perf(r)
    ts = A.trade_stats(tr_db.get(k, []))
    o = orig_grid.loc[lab, "샤프"] if lab in orig_grid.index else np.nan
    rows.append(dict(조합=lab, 형성=k[0], 방법=k[1], 규칙=k[2], 진입=k[3], 손절="없음" if k[4] is None else k[4], **st, **ts, 원본샤프=o))
g_db = pd.DataFrame(rows).set_index("조합").sort_values("샤프", ascending=False)
g_db.to_csv(A.RES / "0_재현_DB_격자.csv", encoding="utf-8-sig")
base = g_db[(g_db["형성"] == 252) & (g_db["진입"] == 2.0) & (g_db["손절"] == 4.0)]
P(A.md(base[["CAGR", "변동성", "샤프", "MDD", "매매수", "승률", "회평균", "수렴비율", "손절비율", "원본샤프"]],
       pct=("CAGR", "변동성", "MDD", "승률", "회평균", "수렴비율", "손절비율")))
for meth in A.METHODS:
    sub = g_db[g_db["방법"] == meth].dropna(subset=["원본샤프"])
    P(f"{meth}: 격자 32개 원본 샤프와 상관 {sub['샤프'].corr(sub['원본샤프']):.3f}, 평균 차이 {np.mean(sub['샤프'] - sub['원본샤프']):+.3f}, 최대 절대차 {np.max(np.abs(sub['샤프'] - sub['원본샤프'])):.3f}")
P(f"격자 96개 중 샤프 > 0: {(g_db['샤프'] > 0).sum()}개 (원본 57개), 최고 {g_db.index[0]} {g_db['샤프'].iloc[0]:.2f} (원본 최고 PCA · 공적분 · 형성252 · 진입2.0 · 손절없음 0.56)")

# ---------------------------------------------------------------- 3) 같은 규칙, 상장폐지 포함 패널
P("\n== 같은 규칙을 상장폐지 포함 패널 자료로 (신호 종가 체결 그대로) ==")
lat_p = {F: A.load_lat("panel", F, 42, "ae")["lat"] for F in FORMS}
res_p, tr_p, pl_p = A.run(Dp, lat_p, forms=FORMS, grid=GRID)
rows = []
for k, r in res_p.items():
    st = A.perf(r)
    ts = A.trade_stats(tr_p.get(k, []))
    lab = A.label(k)
    rows.append(dict(조합=lab, 형성=k[0], 방법=k[1], 규칙=k[2], 진입=k[3], 손절="없음" if k[4] is None else k[4], **st, **ts,
                     DB샤프=g_db.loc[lab, "샤프"] if lab in g_db.index else np.nan))
g_p = pd.DataFrame(rows).set_index("조합").sort_values("샤프", ascending=False)
g_p.to_csv(A.RES / "0_패널_격자.csv", encoding="utf-8-sig")
base_p = g_p[(g_p["형성"] == 252) & (g_p["진입"] == 2.0) & (g_p["손절"] == 4.0)]
P(A.md(base_p[["CAGR", "변동성", "샤프", "MDD", "매매수", "승률", "회평균", "수렴비율", "손절비율", "DB샤프"]],
       pct=("CAGR", "변동성", "MDD", "승률", "회평균", "수렴비율", "손절비율")))
P(f"격자 96개 중 샤프 > 0: {(g_p['샤프'] > 0).sum()}개, 최고 {g_p.index[0]} {g_p['샤프'].iloc[0]:.2f}, 중앙값 {g_p['샤프'].median():.2f}")
for rule in A.RULES:
    P(f"  규칙 {rule}: 격자 24개 평균 샤프 {g_p[g_p['규칙'] == rule]['샤프'].mean():+.3f} (DB {g_db[g_db['규칙'] == rule]['샤프'].mean():+.3f})")
for meth in A.METHODS:
    P(f"  방법 {meth}: 격자 32개 평균 샤프 {g_p[g_p['방법'] == meth]['샤프'].mean():+.3f} (DB {g_db[g_db['방법'] == meth]['샤프'].mean():+.3f})")

# ---------------------------------------------------------------- 4) 데이터 검사
P("\n== 데이터 검사 (패널) ==")
lim = pd.Series(np.where(Dp["days"] < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=Dp["days"])
inU = []
for y in range(2012, 2027):
    univ = [c for c in Dp["top"].get(y - 1, []) if c in Dp["ret"].columns]
    inU.append(Dp["ret"].loc[str(y), univ].abs().gt(lim.loc[str(y)] + 0.005, axis=0).sum().sum())
P(f"유니버스 안 하루 수익률 가격제한폭(+0.5%p 여유) 초과: {int(sum(inU))}건")
big = []
for y in range(2012, 2027):
    univ = [c for c in Dp["top"].get(y - 1, []) if c in Dp["ret"].columns]
    sub = Dp["ret"].loc[str(y), univ].stack()
    big.append(sub[sub.abs() > lim.reindex(sub.index.get_level_values(0)).values + 0.005])
big = pd.concat(big)
if len(big):
    P("  초과 사례: " + ", ".join(f"{d.date()} {Dp['names'].get(c, c)}({c}) {v:+.1%}" for (d, c), v in big.items()))
# 상장폐지 포함 여부
codes_all = sorted(set(c for y in range(2011, 2026) for c in Dp["top"].get(y, [])))
dl = [c for c in codes_all if c in Dp["delist"]]
P(f"2011~2025 유니버스에 한 번이라도 든 종목 {len(codes_all)}개 중 상장폐지 종목 {len(dl)}개: " + ", ".join(f"{Dp['names'].get(c, c)}({Dp['delist'][c]})" for c in dl[:20]))
codes_db = sorted(set(c for y in range(2011, 2026) for c in Dd["top"].get(y, [])))
P(f"DB 자료 유니버스 종목 {len(codes_db)}개, 패널에만 있는 종목 {len(set(codes_all) - set(codes_db))}개, DB에만 있는 종목 {len(set(codes_db) - set(codes_all))}개")
# 대표 조합 일간 상·하위 5일, 변동성 배수
key_rep = (252, "오토인코더", "업종+공적분", 2.0, 4.0)
key_best = (252, "PCA", "공적분", 2.0, None)
for nm, k in (("오토인코더 · 업종+공적분 (처음 설정)", key_rep), ("PCA · 공적분 · 손절없음 (원본 격자 최고)", key_best)):
    r = res_p[k]
    P(f"[{nm}] 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nlargest(5).items()))
    P(f"[{nm}] 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nsmallest(5).items()))
    P(f"[{nm}] 변동성 / 코스피 = {r.std() / ksr.reindex(r.index).std():.2f}배, 코스피와 일수익 상관 {r.corr(ksr.reindex(r.index)):.3f}")
pd.DataFrame({A.label(k): v for k, v in res_p.items()}).to_csv(A.RES / "0_패널_일수익.csv", encoding="utf-8-sig")
pl_p.to_csv(A.RES / "0_패널_짝목록.csv", encoding="utf-8-sig", index=False)
pickle.dump(dict(res_db=res_db, tr_db=tr_db, res_p=res_p, tr_p=tr_p), open(A.WORK / "step0.pkl", "wb"))
open(A.RES / "0_base_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
