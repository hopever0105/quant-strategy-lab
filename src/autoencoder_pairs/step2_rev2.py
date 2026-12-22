# -*- coding: utf-8 -*-
"""
보완 2 (보완 1 결과를 보고 고친 것 전부) — 기준: 상장폐지 포함 패널, 다음 날 체결, 마지막 날 청산 비용, 비용 0.2%, 형성 252, 진입 2
 A. 무작위 짝 대조 위치: 같은 규칙을 통과한 무작위 짝 200번 분포에서 실제 방법(오토인코더 시드42·5개 평균, PCA, 상관)의 백분위
 B. 표본 밖 기간: 2006-01 ~ 2012-07 (14개 기간, 원본·보완 1이 안 본 기간), 같은 규칙 그대로 + 2006~2026 전체
 C. 공매도 금지 기간(2023-11-06 ~ 2025-03-30) 수익 0 처리 — 실제로 못 했던 매매 빼기
 D. 수익 원천: 청산 사유별 기여(수렴·손절·기간끝), 방향별, 상위 5% 매매 빼기, 연도별
 E. 재무 특성 오토인코더(시가총액·PER·PBR·PSR 순위를 수익률 옆에) vs 수익률만, 같은 시드 42~44, 재무 자료 있는 2020-01~
 F. 유니버스 상위 200 (PCA·상관만 — 오토인코더는 새로 학습해야 해서 제외)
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


G2 = [(2.0, 4.0), (2.0, None)]
SEEDS = [42, 43, 44, 45, 46]
ksr = DM.load_kospi().pct_change()
KW = dict(forms=(252,), grid=G2, delay=1, fix_last=True)


def row(lab, r, tl, **kw):
    st = A.perf(r)
    ts = A.trade_stats(tl)
    m, t = A.nw_t(r)
    return dict(조합=lab, **kw, **st, 연평균=m, t=t, **ts)


def avg_dist_factory(lats):
    def f(univ, x, s, F):
        ds = [A.euclid(lt[s]) for lt in lats.values() if s in lt]
        return np.mean(ds, axis=0) if ds else A.corr_dist(x) * np.nan
    return f


Dp = A.load_data("panel")
CO = A.Coint(Dp).preload(Dp, A.WORK / "coint_panel_F252.pkl", 252)
lat12 = {sd: A.load_lat("panel", 252, sd, "ae")["lat"] for sd in SEEDS}
res, trs, pls = {}, {}, {}
r_, t_, p_ = A.run(Dp, {252: lat12[42]}, CO=CO, **KW)
res.update({("시드42",) + k[1:]: v for k, v in r_.items()})
trs.update({("시드42",) + k[1:]: v for k, v in t_.items()})
r_, t_, p_ = A.run(Dp, {}, CO=CO, methods=["AE5평균"], extra_dist={"AE5평균": avg_dist_factory(lat12)}, **KW)
res.update({("평균",) + k[1:]: v for k, v in r_.items()})
trs.update({("평균",) + k[1:]: v for k, v in t_.items()})

# ---------------------------------------------------------------- A. 무작위 짝 백분위
P("== A. 무작위 짝 대조 (같은 규칙 통과 무작위 짝 200번, 2013~2026) ==")
rnd = pd.read_csv(A.RES / "1_D_무작위짝_panel_F252.csv")
rnd["손절"] = rnd["손절"].astype(str).replace({"4.0": "4", "없음": "없음"})
rowsA = []
for rule in A.RULES:
    for stop in (4.0, None):
        sk = "4" if stop == 4.0 else "없음"
        dist = rnd[(rnd["규칙"] == rule) & (rnd["손절"] == sk)]["샤프"].values
        line = {"규칙": rule, "손절": sk, "무작위 평균": dist.mean(), "무작위 5%": np.percentile(dist, 5), "무작위 95%": np.percentile(dist, 95)}
        for lab, key in (("오토인코더 시드42", ("시드42", "오토인코더", rule, 2.0, stop)), ("오토인코더 5개 평균", ("평균", "AE5평균", rule, 2.0, stop)),
                         ("PCA", ("시드42", "PCA", rule, 2.0, stop)), ("상관계수", ("시드42", "상관계수", rule, 2.0, stop))):
            sh = A.perf(res[key])["샤프"]
            line[lab] = sh
            line[lab + " 백분위"] = float((dist < sh).mean())
        rowsA.append(line)
gA = pd.DataFrame(rowsA).set_index("규칙")
gA.to_csv(A.RES / "2_A_무작위백분위.csv", encoding="utf-8-sig")
P(A.md(gA, pct=[c for c in gA.columns if "백분위" in c]))

# ---------------------------------------------------------------- B. 표본 밖 기간 2006~2012
P("\n== B. 표본 밖 기간 2006-01 ~ 2012-07 (같은 규칙, 상장폐지 포함 패널) ==")
D5 = A.load_data("panel", "2005-01-01")
CO5 = A.Coint(D5)
CO5.preload(D5, A.WORK / "coint_panel_F252.pkl", 252)          # 2013~ 기간은 같은 날짜·같은 가격이라 p 행렬 그대로 씀
lat5 = {}
for sd in SEEDS:
    v = A.load_lat("panel2005", 252, sd, "ae")
    if v is not None:
        lt = {s: x for s, x in v["lat"].items() if s < pd.Timestamp("2013-01-01")}
        lt.update(lat12[sd])                                       # 2013~ 는 보완 1과 같은 입력·같은 시드 -> 같은 잠재좌표(아래에서 확인)
        lat5[sd] = lt
chk = A.load_lat("panel2005", 252, 42, "ae")
if chk is not None:
    s13 = [s for s in chk["lat"] if s >= pd.Timestamp("2013-01-01")]
    if s13:
        P(f"확인: 2005년 시작 자료로 학습한 {s13[0].date()} 잠재좌표와 보완 1 것의 최대 차 {np.abs(chk['lat'][s13[0]] - lat12[42][s13[0]]).max():.2e}")
P(f"2005년 시작 오토인코더 시드 {sorted(lat5)}, 기간 수 {[len(v) for v in lat5.values()]}")
pre = [s for s in A.starts(D5) if s < pd.Timestamp("2013-01-01")]
allp = A.starts(D5)
rowsB = []
for nm, plist in (("2006~2012 (표본 밖)", pre), ("2006~2026 전체", allp)):
    r1, t1, _ = A.run(D5, {252: lat5.get(42, {})}, CO=CO5, period_list=plist, keep_pairs=False, **KW)
    r2, t2, _ = A.run(D5, {}, CO=CO5, period_list=plist, methods=["AE5평균"], extra_dist={"AE5평균": avg_dist_factory(lat5)}, keep_pairs=False, **KW)
    for d_, tt in ((r1, t1), (r2, t2)):
        for k, v in d_.items():
            rowsB.append(row(f"{nm} · {k[1]} · {k[2]} · 손절{'없음' if k[4] is None else k[4]}", v, tt.get(k, []), 구간=nm, 방법=k[1], 규칙=k[2],
                             손절="없음" if k[4] is None else "4"))
gB = pd.DataFrame(rowsB).set_index("조합")
gB.to_csv(A.RES / "2_B_표본밖기간.csv", encoding="utf-8-sig")
for nm in ("2006~2012 (표본 밖)", "2006~2026 전체"):
    piv = gB[gB["구간"] == nm].pivot_table(index=["규칙", "손절"], columns="방법", values="샤프")
    P(f"[{nm}] 샤프")
    P(A.md(piv.reset_index().set_index("규칙")))
sub = gB[gB["구간"] == "2006~2012 (표본 밖)"]
P(f"표본 밖 32칸 샤프 > 0: {(sub['샤프'] > 0).sum()}/{len(sub)}, 평균 {sub['샤프'].mean():+.3f}")
key = sub[(sub["방법"] == "AE5평균") & (sub["규칙"] == "공적분") & (sub["손절"] == "4")]
if len(key):
    P(f"보완 1 후보 '오토인코더 5개 평균 + 공적분 · 손절4' 표본 밖: 샤프 {key['샤프'].iloc[0]:.3f}, CAGR {key['CAGR'].iloc[0]:.2%}, 연평균 {key['연평균'].iloc[0]:+.2%}(t {key['t'].iloc[0]:.2f}), 매매 {key['매매수'].iloc[0]}")

# ---------------------------------------------------------------- C. 공매도 금지 기간
P("\n== C. 공매도 금지 기간(2023-11-06 ~ 2025-03-30) 수익 0 처리 ==")
ban = (pd.Timestamp("2023-11-06"), pd.Timestamp("2025-03-30"))
rowsC = []
for key in [("평균", "AE5평균", "공적분", 2.0, 4.0), ("시드42", "오토인코더", "업종+공적분", 2.0, 4.0), ("시드42", "상관계수", "업종+공적분", 2.0, 4.0),
            ("시드42", "PCA", "공적분", 2.0, 4.0), ("시드42", "오토인코더", "기본", 2.0, None)]:
    r = res[key]
    r2 = r.copy()
    r2[(r2.index >= ban[0]) & (r2.index <= ban[1])] = 0.0
    a, b = A.perf(r), A.perf(r2)
    rowsC.append(dict(칸=" · ".join(str(x) for x in key[1:3]) + f" · 손절{'없음' if key[4] is None else 4}", 원래샤프=a["샤프"], 금지기간0샤프=b["샤프"],
                      원래CAGR=a["CAGR"], 금지기간0CAGR=b["CAGR"], 금지기간수익=float((1 + r[(r.index >= ban[0]) & (r.index <= ban[1])]).prod() - 1)))
gC = pd.DataFrame(rowsC).set_index("칸")
P(A.md(gC, pct=("원래CAGR", "금지기간0CAGR", "금지기간수익")))
gC.to_csv(A.RES / "2_C_공매도금지.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- D. 수익 원천
P("\n== D. 수익 원천 (매매 단위, 비용 뒤) ==")
rowsD = []
for key in [("평균", "AE5평균", "공적분", 2.0, 4.0), ("시드42", "상관계수", "업종+공적분", 2.0, 4.0), ("시드42", "오토인코더", "기본", 2.0, None),
            ("시드42", "PCA", "공적분", 2.0, 4.0)]:
    t = pd.DataFrame(trs[key])
    lab = " · ".join(str(x) for x in key[1:3]) + f" · 손절{'없음' if key[4] is None else 4}"
    tot = t["수익"].sum()
    d = dict(칸=lab, 매매=len(t), 합계=tot)
    for rs in ("수렴", "손절", "기간끝"):
        s = t[t["사유"] == rs]
        d[f"{rs} 건수"] = len(s)
        d[f"{rs} 합"] = s["수익"].sum()
        d[f"{rs} 평균"] = s["수익"].mean() if len(s) else np.nan
    d["A공매도 합"] = t[t["방향"] == -1]["수익"].sum()
    d["A매수 합"] = t[t["방향"] == 1]["수익"].sum()
    srt = t["수익"].sort_values(ascending=False)
    d["상위5% 뺀 합"] = srt.iloc[int(np.ceil(len(srt) * 0.05)):].sum()
    d["상위10건"] = srt.iloc[:10].sum()
    rowsD.append(d)
    yr = res[key].groupby(res[key].index.year).apply(lambda x: (1 + x).prod() - 1)
    P(f"[{lab}] 연도별: " + " ".join(f"{y}:{v:+.1%}" for y, v in yr.items()) + f" / 플러스 해 {(yr > 0).sum()}/{len(yr)}")
gD = pd.DataFrame(rowsD).set_index("칸")
P(A.md(gD, pct=[c for c in gD.columns if "합" in c or "평균" in c or c == "상위10건"]))
gD.to_csv(A.RES / "2_D_수익원천.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- E. 재무 특성 오토인코더
P("\n== E. 재무 특성 오토인코더 vs 수익률만 (같은 시드 42~44, 재무 있는 기간) ==")
rowsE = []
for sd in (42, 43, 44):
    lf = A.load_lat("panel", 252, sd, "fin")
    if lf is None:
        continue
    plist = sorted(lf["lat"].keys())
    for nm, lt in (("수익률+재무", lf["lat"]), ("수익률만", lat12[sd])):
        r_, t_, _ = A.run(Dp, {252: lt}, CO=CO, methods=["오토인코더"], rules=["기본", "업종", "공적분"], period_list=plist, sector=Dp["sec_krx"],
                          keep_pairs=False, **KW)
        for k, v in r_.items():
            rowsE.append(row(f"시드{sd} · {nm} · {k[2]} · 손절{'없음' if k[4] is None else 4}", v, t_.get(k, []), 시드=sd, 입력=nm, 규칙=k[2],
                             손절="없음" if k[4] is None else "4", 기간수=len(plist)))
if rowsE:
    gE = pd.DataFrame(rowsE).set_index("조합")
    gE.to_csv(A.RES / "2_E_재무오토인코더.csv", encoding="utf-8-sig")
    piv = gE.pivot_table(index=["규칙", "손절"], columns="입력", values="샤프", aggfunc="mean")
    P(f"기간 {int(gE['기간수'].iloc[0])}개, 시드 3개 평균 샤프 (업종은 KRX 업종)")
    P(A.md(piv.reset_index().set_index("규칙")))
    piv2 = gE.pivot_table(index=["규칙", "손절", "시드"], columns="입력", values="샤프")
    P("  시드별: " + "; ".join(f"{i[0]}·{i[1]}·{i[2]} 재무 {r['수익률+재무']:.2f}/수익률 {r['수익률만']:.2f}" for i, r in piv2.iterrows()))

# ---------------------------------------------------------------- F. 유니버스 200
P("\n== F. 유니버스 상위 200 (PCA·상관, 2013~2026) ==")
D2 = A.load_data("panel", "2012-01-01", universe=200)
r_, t_, _ = A.run(D2, {}, methods=["PCA", "상관계수"], keep_pairs=False, **KW)
rowsF = [row(f"{k[1]} · {k[2]} · 손절{'없음' if k[4] is None else 4}", v, t_.get(k, []), 방법=k[1], 규칙=k[2], 손절="없음" if k[4] is None else "4")
         for k, v in r_.items()]
gF = pd.DataFrame(rowsF).set_index("조합")
gF.to_csv(A.RES / "2_F_유니버스200.csv", encoding="utf-8-sig")
piv = gF.pivot_table(index=["규칙", "손절"], columns="방법", values="샤프")
base100 = {(k[2], "없음" if k[4] is None else "4", k[1]): A.perf(v)["샤프"] for k, v in res.items() if k[0] == "시드42" and k[1] in ("PCA", "상관계수")}
piv["PCA (상위100)"] = [base100.get((i[0], i[1], "PCA")) for i in piv.index]
piv["상관계수 (상위100)"] = [base100.get((i[0], i[1], "상관계수")) for i in piv.index]
P(A.md(piv.reset_index().set_index("규칙")))

pickle.dump(dict(res=res, trs=trs), open(A.WORK / "step2.pkl", "wb"))
pd.DataFrame({" · ".join(str(x) for x in k): v for k, v in res.items()}).to_csv(A.RES / "2_일수익.csv", encoding="utf-8-sig")
open(A.RES / "2_rev2_console.txt", "w", encoding="utf-8").write("\n".join(OUT))
