# -*- coding: utf-8 -*-
"""
보완 1 (기본 회차 결과를 보고 고친 것 전부) — 자료는 상장폐지 포함 패널
 A. 체결: 신호 다음 거래일 종가 체결(delay 1) + 기간 마지막 날 청산 비용 넣기 → 96칸 격자 전체 다시
 B. 오토인코더 시드 42~46 따로 + 5개 거리 평균
 C. 비용 0 / 0.2% / 0.4% (한 종목 한쪽)
 D. 무작위 짝 대조: 거리 대신 무작위 순서로 같은 규칙(업종·공적분) 통과 짝 고르기 200번 (step1b_random.py 에서, 공적분 p 행렬 미리 계산)
 E. 업종 정의: 현재 WICS(kor_sector, 상장폐지 종목 없음) vs KRX 업종(listing_info, 상장폐지 포함)
 F. 공적분 검정 개수: 가까운 순 60개 vs 300개 vs 전부
 G. 격자 선택 편향: 기간마다 그 전 기간들의 성과가 가장 좋았던 조합을 골라 다음 기간에 쓰기(확장 창)
 H. 일수익 평균의 Newey-West t, 코스피와 상관
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_lib as A
import data as DM

OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


GRID = [(e, s) for e in (2.0, 1.5) for s in (4.0, None)]
FORMS = (252, 126)
SEEDS = [42, 43, 44, 45, 46]
Dp = A.load_data("panel")
ksr = DM.load_kospi().pct_change()
CO = A.Coint(Dp)
for F in FORMS:
    pth = A.WORK / f"coint_panel_F{F}.pkl"
    if pth.exists():
        CO.preload(Dp, pth, F)
P(f"공적분 캐시 {len(CO.c):,}개 미리 넣음")


def row(lab, r, tl, **kw):
    st = A.perf(r)
    ts = A.trade_stats(tl)
    m, t = A.nw_t(r)
    return dict(조합=lab, **kw, **st, 연평균=m, t=t, 코스피상관=float(r.corr(ksr.reindex(r.index))), **ts)


ALL = []
# ---------------------------------------------------------------- A. 다음 날 체결 + 마지막 날 비용, 96칸
lat42 = {F: A.load_lat("panel", F, 42, "ae")["lat"] for F in FORMS}
res0, tr0, _ = A.run(Dp, lat42, forms=FORMS, grid=GRID, delay=0, fix_last=True, CO=CO, keep_pairs=False)
res1, tr1, pl1 = A.run(Dp, lat42, forms=FORMS, grid=GRID, delay=1, fix_last=True, CO=CO)
rows = []
for k in res1:
    a0 = A.perf(res0[k])["샤프"]
    rows.append(row(A.label(k), res1[k], tr1.get(k, []), 형성=k[0], 방법=k[1], 규칙=k[2], 진입=k[3],
                    손절="없음" if k[4] is None else k[4], 같은날체결샤프=a0))
gA = pd.DataFrame(rows).set_index("조합").sort_values("샤프", ascending=False)
gA.to_csv(A.RES / "1_A_다음날체결_격자.csv", encoding="utf-8-sig")
P("== A. 다음 날 체결 + 마지막 날 청산 비용 (패널, 96칸) ==")
P(f"샤프 > 0: {(gA['샤프'] > 0).sum()}/96 (같은 날 체결 {(gA['같은날체결샤프'] > 0).sum()}/96), 중앙값 {gA['샤프'].median():.3f} (같은 날 {gA['같은날체결샤프'].median():.3f}), "
  f"최고 {gA.index[0]} {gA['샤프'].iloc[0]:.2f}")
P(f"같은 날 → 다음 날 샤프 변화 평균 {np.mean(gA['샤프'] - gA['같은날체결샤프']):+.3f}")
for rule in A.RULES:
    s = gA[gA["규칙"] == rule]
    P(f"  규칙 {rule}: 평균 샤프 {s['샤프'].mean():+.3f} (같은 날 {s['같은날체결샤프'].mean():+.3f}), 양수 {(s['샤프'] > 0).sum()}/24, 1회 평균 {s['회평균'].mean():+.2%}")
for meth in A.METHODS:
    s = gA[gA["방법"] == meth]
    P(f"  방법 {meth}: 평균 샤프 {s['샤프'].mean():+.3f} (같은 날 {s['같은날체결샤프'].mean():+.3f}), 양수 {(s['샤프'] > 0).sum()}/32")
base = gA[(gA["형성"] == 252) & (gA["진입"] == 2.0)]
P(A.md(base[["손절", "CAGR", "변동성", "샤프", "MDD", "연평균", "t", "매매수", "승률", "회평균", "수렴비율", "손절비율", "같은날체결샤프"]].sort_values("샤프", ascending=False),
       pct=("CAGR", "변동성", "MDD", "연평균", "승률", "회평균", "수렴비율", "손절비율")))

# ---------------------------------------------------------------- B. 시드
P("\n== B. 오토인코더 시드 42~46 (형성 252, 진입 2, 다음 날 체결) ==")
lats = {sd: A.load_lat("panel", 252, sd, "ae") for sd in SEEDS}
lats = {sd: v["lat"] for sd, v in lats.items() if v is not None}
P(f"시드 {sorted(lats)} 사용")
rowsB = []
G2 = [(2.0, 4.0), (2.0, None)]
for sd, lt in lats.items():
    r_, t_, pl_ = A.run(Dp, {252: lt}, forms=(252,), methods=["오토인코더"], grid=G2, delay=1, fix_last=True, CO=CO)
    for k, v in r_.items():
        rowsB.append(row(f"시드{sd} · {k[2]} · 손절{k[4]}", v, t_.get(k, []), 시드=sd, 규칙=k[2], 손절=k[4]))
    if sd == 42:
        pl42 = pl_


def avg_dist(univ, x, s, F):
    ds = [A.euclid(lt[s]) for lt in lats.values() if s in lt]
    return np.mean(ds, axis=0)


r_, t_, plavg = A.run(Dp, {}, forms=(252,), methods=["AE평균"], grid=G2, delay=1, fix_last=True, CO=CO, extra_dist={"AE평균": avg_dist})
for k, v in r_.items():
    rowsB.append(row(f"시드5평균거리 · {k[2]} · 손절{k[4]}", v, t_.get(k, []), 시드="평균", 규칙=k[2], 손절=k[4]))
gB = pd.DataFrame(rowsB).set_index("조합")
gB.to_csv(A.RES / "1_B_시드.csv", encoding="utf-8-sig")
for rule in A.RULES:
    for stp in (4.0, None):
        s = gB[(gB["규칙"] == rule) & (gB["손절"].astype(str) == str(stp)) & (gB["시드"] != "평균")]
        av = gB[(gB["규칙"] == rule) & (gB["손절"].astype(str) == str(stp)) & (gB["시드"] == "평균")]["샤프"]
        P(f"  {rule} · 손절{stp}: 시드별 샤프 " + " / ".join(f"{v:.2f}" for v in s["샤프"]) +
          f" (평균 {s['샤프'].mean():.3f} ± {s['샤프'].std():.3f}), 거리 평균 {av.iloc[0] if len(av) else np.nan:.3f}")
# 시드끼리 같은 짝 비율
pairs_by_seed = {}
for sd, lt in lats.items():
    ps = {}
    for s in A.starts(Dp):
        bx = A.build_x(Dp, s, 252)
        if bx is None or s not in lt:
            continue
        univ = bx[0]
        ps[s] = set(frozenset(p[:2]) for p in A.pick(A.euclid(lt[s]), univ, 10, "기본", bx[2], CO, Dp["sec_wics"]))
    pairs_by_seed[sd] = ps
sds = sorted(pairs_by_seed)
ov = []
for i in range(len(sds)):
    for j in range(i + 1, len(sds)):
        a, b = pairs_by_seed[sds[i]], pairs_by_seed[sds[j]]
        ov.append(np.mean([len(a[s] & b[s]) / 10 for s in a if s in b]))
P(f"  '기본' 규칙 짝 10개 중 시드끼리 같은 짝 비율 평균 {np.mean(ov):.1%} (시드 쌍 {len(ov)}개)")

# ---------------------------------------------------------------- C. 비용
P("\n== C. 비용 (형성 252, 진입 2, 다음 날 체결) ==")
rowsC = []
for cost in (0.0, 0.002, 0.004):
    r_, t_, _ = A.run(Dp, {252: lat42[252]}, forms=(252,), grid=G2, delay=1, fix_last=True, CO=CO, cost=cost, keep_pairs=False)
    for k, v in r_.items():
        rowsC.append(row(f"비용{cost:.1%} · {k[1]} · {k[2]} · 손절{k[4]}", v, t_.get(k, []), 비용=cost, 방법=k[1], 규칙=k[2], 손절=k[4]))
gC = pd.DataFrame(rowsC).set_index("조합")
gC.to_csv(A.RES / "1_C_비용.csv", encoding="utf-8-sig")
piv = gC.pivot_table(index=["방법", "규칙", "손절"], columns="비용", values="샤프")
piv.columns = [f"비용 {c:.1%}" for c in piv.columns]
P(A.md(piv.reset_index().set_index("방법")))

# ---------------------------------------------------------------- E. 업종 정의
P("\n== E. 업종 정의 (형성 252, 진입 2, 다음 날 체결) ==")
rowsE = []
for nm, sec in (("WICS 현재", Dp["sec_wics"]), ("KRX 업종(상장폐지 포함)", Dp["sec_krx"])):
    r_, t_, _ = A.run(Dp, {252: lat42[252]}, forms=(252,), rules=["업종", "업종+공적분"], grid=G2, delay=1, fix_last=True, CO=CO,
                      sector=sec, keep_pairs=False)
    for k, v in r_.items():
        rowsE.append(row(f"{nm} · {k[1]} · {k[2]} · 손절{k[4]}", v, t_.get(k, []), 업종정의=nm, 방법=k[1], 규칙=k[2], 손절=k[4]))
gE = pd.DataFrame(rowsE).set_index("조합")
gE.to_csv(A.RES / "1_E_업종정의.csv", encoding="utf-8-sig")
piv = gE.pivot_table(index=["방법", "규칙", "손절"], columns="업종정의", values="샤프")
P(A.md(piv.reset_index().set_index("방법")))
u_all = sorted(set(c for y in range(2011, 2026) for c in Dp["top"].get(y, [])))
P(f"  유니버스 종목 {len(u_all)}개 중 WICS 업종 없음 {sum(c not in Dp['sec_wics'] for c in u_all)}개, KRX 업종 없음 {sum(c not in Dp['sec_krx'] for c in u_all)}개")

# ---------------------------------------------------------------- F. 공적분 검정 개수
P("\n== F. 공적분 검정 개수 (형성 252, 진입 2, 다음 날 체결) ==")
rowsF = []
for ct in (60, 300, 5000):
    r_, t_, pl_ = A.run(Dp, {252: lat42[252]}, forms=(252,), rules=["공적분", "업종+공적분"], grid=G2, delay=1, fix_last=True, CO=CO,
                        coint_try=ct)
    npairs = pl_.groupby(["방법", "규칙", "기간"]).size().groupby(["방법", "규칙"]).mean() if len(pl_) else pd.Series(dtype=float)
    for k, v in r_.items():
        rowsF.append(row(f"검정{ct} · {k[1]} · {k[2]} · 손절{k[4]}", v, t_.get(k, []), 검정=ct, 방법=k[1], 규칙=k[2], 손절=k[4],
                         기간당짝=float(npairs.get((k[1], k[2]), np.nan))))
gF = pd.DataFrame(rowsF).set_index("조합")
gF.to_csv(A.RES / "1_F_검정개수.csv", encoding="utf-8-sig")
piv = gF.pivot_table(index=["방법", "규칙", "손절"], columns="검정", values="샤프")
piv.columns = [f"검정 {c}" for c in piv.columns]
P(A.md(piv.reset_index().set_index("방법")))
piv2 = gF.pivot_table(index=["방법", "규칙"], columns="검정", values="기간당짝")
P("  기간당 짝 수: " + "; ".join(f"{i[0]}·{i[1]} " + "/".join(f"{v:.1f}" for v in r) for i, r in piv2.iterrows()))

# ---------------------------------------------------------------- G. 격자 선택 편향 (확장 창으로 고르기)
P("\n== G. 격자 선택 편향: 기간마다 그 전 기간까지 누적 성과 최고 조합을 다음 기간에 (96칸, 다음 날 체결) ==")
keys = list(res1.keys())
st_list = [s for s in A.starts(Dp)]
per = {}
for k in keys:
    r = res1[k]
    per[k] = {s: r.loc[s:].iloc[:A.TRADE] for s in st_list if s in r.index}
sel_ret, sel_log = [], []
for i, s in enumerate(st_list):
    past = st_list[:i]
    if len(past) < 4:
        continue
    score = {}
    for k in keys:
        rr = pd.concat([per[k][p] for p in past if p in per[k]])
        rr = rr[~rr.index.duplicated()]
        score[k] = rr.mean() / rr.std() if rr.std() > 0 else -9
    kb = max(score, key=score.get)
    if s in per[kb]:
        sel_ret.append(per[kb][s])
        sel_log.append(dict(기간=s.date(), 고른조합=A.label(kb), 과거샤프=score[kb] * np.sqrt(252), 그기간수익=float((1 + per[kb][s]).prod() - 1)))
sel = A.concat(sel_ret)
gl = pd.DataFrame(sel_log)
gl.to_csv(A.RES / "1_G_확장창선택.csv", encoding="utf-8-sig", index=False)
st = A.perf(sel)
m, t = A.nw_t(sel)
same = {k: A.perf(res1[k].loc[sel.index.min():])["샤프"] for k in keys}
P(f"확장 창으로 고른 조합 성과({sel.index.min().date()}~): CAGR {st['CAGR']:.2%}, 샤프 {st['샤프']:.3f}, MDD {st['MDD']:.2%}, 연평균 {m:+.2%}(t {t:.2f}) "
  f"/ 같은 기간 96칸 샤프 중앙값 {np.median(list(same.values())):.3f}, 사후 최고 {max(same.values()):.3f}")
P("  고른 조합 바뀐 횟수 " + str((gl["고른조합"] != gl["고른조합"].shift()).sum() - 1) + ", 가장 많이 고른 것: " + gl["고른조합"].value_counts().head(3).to_string().replace("\n", " / "))

# ---------------------------------------------------------------- 저장
pickle.dump(dict(res1=res1, tr1=tr1, pl1=pl1), open(A.WORK / "step1.pkl", "wb"))
pd.DataFrame({A.label(k): v for k, v in res1.items()}).to_csv(A.RES / "1_A_일수익.csv", encoding="utf-8-sig")
open(A.RES / "1_rev1_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
