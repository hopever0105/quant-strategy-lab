# -*- coding: utf-8 -*-
"""1-18 0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + DART 재무 수집 확인
출력: results/0_기준값점검.csv · 0_데이터검사.csv · 0_재무수집.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import fa_lib as A

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
D = A.load()
c = D["c"]
CHK, DCHK = [], []

# ① 수정주가 보정 건수
CHK.append({"점검": "수정주가 보정 건수(이전 4,088)", "이번": len(c["breaks"]), "기준": 4088, "통과": len(c["breaks"]) == 4088})
# ② 코스피 매수 후 보유: stats() 엔진 vs 직접
b = c["bench"].loc["2015-01-01":].dropna()
eng = A.stats(b)["CAGR"]
direct = (c["idx"].loc[b.index[-1]] / c["idx"].loc[:b.index[0]].iloc[-2]) ** (252 / len(b)) - 1
CHK.append({"점검": "코스피 매수 후 보유 CAGR 엔진 vs 지수 직접(2015~)", "이번": round(eng, 4), "기준": round(direct, 4),
            "통과": abs(eng - direct) < 0.00005})
# ③ 비용: 1,000만 원 진입 1회 비용
z = np.array([0.0, 2.5, 2.5, 2.5, 2.5])
net, _ = A.sim(z, np.zeros(5), np.zeros(5), 2.0, 4.0, 0.002)
won = -net.sum() * 1e7
CHK.append({"점검": "1,000만 원 짝 진입 1회 비용(원) 엔진 vs 직접(0.20%)", "이번": round(won), "기준": 20000, "통과": abs(won - 20000) < 1})
# ④ 동일가중(시총 상위 500) vs 코스피 연수익
R = c["r"]
yrs = range(2015, 2027)
ew = []
for me, u in c["uni"].items():
    if me.year < 2014:
        continue
    nxt = R.index[(R.index > me)][:23]
    cols = [x for x in u if x in R.columns]
    ew.append(R.loc[nxt, cols].astype(float).mean(1))
ew = A.cat(ew).loc["2015-01-01":]
ye = (1 + ew).groupby(ew.index.year).prod() - 1
yb = (1 + b).groupby(b.index.year).prod() - 1
CHK.append({"점검": "시총 상위 500 동일가중 − 코스피 연수익 차 평균 / 연수익 상관", "이번": round((ye - yb).mean(), 4),
            "기준": round(ye.corr(yb), 2), "통과": ye.corr(yb) > 0.7})
# ⑤ 짝 매매 엔진이 4-2 와 같은지: 같은 규칙 손계산(무작위 z)
rng = np.random.default_rng(0)
zz = np.cumsum(rng.normal(0, 0.5, 126))
ra, rb = rng.normal(0, 0.02, 126), rng.normal(0, 0.02, 126)
net, tr = A.sim(zz, ra, rb, 2.0, 4.0, 0.002)
pos = np.zeros(126)
cur, blk = 0, False
for i in range(125):
    if cur == 0 and not blk:
        cur = -1 if 2 < zz[i] < 4 else (1 if -4 < zz[i] < -2 else 0)
    elif cur != 0:
        if (cur == -1 and zz[i] <= 0) or (cur == 1 and zz[i] >= 0):
            cur = 0
        elif abs(zz[i]) >= 4:
            cur, blk = 0, True
    pos[i] = cur
held = np.r_[0, pos[:-1]]
hand = held * 0.5 * (ra - rb) - np.r_[0, (np.abs(np.diff(np.r_[0, pos])) * 0.002)[:-1]]
CHK.append({"점검": "짝 매매 엔진 vs 손계산(무작위 z 126일) 누적수익 차", "이번": float(abs(net.sum() - hand.sum())), "기준": 0,
            "통과": abs(net.sum() - hand.sum()) < 1e-12})

# 데이터 검사: 실제로 쓰는 유니버스(기간별 거래대금 상위 100) 안
used = {}
for s in A.starts(D):
    P = A.Period(D, s)
    for x in P.codes:
        used.setdefault(x, []).append(P.trade)
mask = pd.DataFrame(False, index=R.index, columns=sorted(used))
for x, lst in used.items():
    for tix in lst:
        mask.loc[tix, x] = True
Rv = R[mask.columns].astype(float).where(mask)
lim = c["lim"].reindex(Rv.index)
DCHK.append({"항목": "매매 기간 유니버스 안 가격제한폭 초과(+0.5%p 여유)", "값": int(Rv.abs().gt(lim + 0.005, axis=0).sum().sum())})
s_ = Rv.stack()
DCHK.append({"항목": "종목 일간 수익 상위 5", "값": ", ".join(f"{a.date()} {D['nm'].get(bb, bb)} {v:+.1%}" for (a, bb), v in s_.nlargest(5).items())})
DCHK.append({"항목": "종목 일간 수익 하위 5", "값": ", ".join(f"{a.date()} {D['nm'].get(bb, bb)} {v:+.1%}" for (a, bb), v in s_.nsmallest(5).items())})
vr = Rv.std().median()
DCHK.append({"항목": "종목 일간 변동성 중앙값 / 코스피 일간 변동성(배수)", "값": f"{vr:.4f} / {b.std():.4f} ({vr / b.std():.2f}배)"})
DCHK.append({"항목": "기간 수 / 쓴 종목 수 / 기간 평균 종목", "값": f"{len(A.starts(D))} / {len(used)} / {sum(len(v) for v in used.values()) / len(A.starts(D)):.1f}"})
dl = [x for x in used if c["c"][x].last_valid_index() < c["end"] - pd.Timedelta(days=30)]
DCHK.append({"항목": "쓴 종목 중 상장폐지·거래정지(마지막 가격이 끝보다 30일 넘게 전)", "값": f"{len(dl)}개: " + ", ".join(D['nm'].get(x, x) for x in dl[:12])})

# DART 재무 수집 확인
fin = D["fin"]
FC = []
for fy, g in fin.groupby("fy"):
    FC.append({"사업연도": fy, "종목 수": g["code"].nunique(), "순이익 있음": int(g["ni"].notna().sum()),
               "자본 있음": int(g["equity"].notna().sum()), "매출 있음": int(g["sales"].notna().sum()), "사용 시작": f"{fy + 1}-04-01"})
FC = pd.DataFrame(FC)
FC.to_csv(A.OUT / "0_재무수집.csv", index=False, encoding="utf-8-sig")
covs = []
for s in A.starts(D):
    P = A.Period(D, s)
    g = A.fin_snap(D, P.s_prev, P.codes, A.FIN_VAL + A.FIN_QUAL)
    covs.append({"기간시작": s.date(), "종목": len(P.codes), "재무있음": int(g["has_fin"].sum()),
                 **{f"{k} 결측": int(g[k].isna().sum()) for k in A.FIN_VAL + A.FIN_QUAL}})
covs = pd.DataFrame(covs)
covs.to_csv(A.OUT / "0_기간별_재무보유.csv", index=False, encoding="utf-8-sig")
DCHK.append({"항목": "기간별 유니버스 중 DART 재무 보유 비율(최소/중앙/최대)",
             "값": f"{(covs['재무있음'] / covs['종목']).min():.0%} / {(covs['재무있음'] / covs['종목']).median():.0%} / {(covs['재무있음'] / covs['종목']).max():.0%}"})

pd.DataFrame(CHK).to_csv(A.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(A.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
for r in CHK:
    A.p(f"[점검] {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")
for r in DCHK:
    A.p(f"[데이터] {r['항목']}: {r['값']}")
A.p(FC.to_string(index=False))
A.p(covs[["기간시작", "종목", "재무있음"]].to_string(index=False))
A.p(f"끝 {time.time() - t0:.0f}초")
