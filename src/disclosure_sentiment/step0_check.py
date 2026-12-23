# -*- coding: utf-8 -*-
"""S-005 0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 (한국만 — 공시 자료가 한국 DART)
① 유니버스 동일가중 연수익 재현(이전 2.14%) ② 코스피 보유 엔진 vs 직접 ③ 1,000만 원 비용 ④ 수정주가 보정 4,088
⑤ 가격제한폭 초과·종목 일간 상·하위 5·변동성 배수 ⑥ 공시 자료: 주차·건수·점수 분포·종목 매칭률
⑦ 미래정보: 표본일 공시 특징을 원자료(접수일 ≤ d)로 재계산 비교 / 재무 사용 가능일(4월 1일) 위반 수 / 학습 t1 ≤ 검증 − 5거래일
출력: results/0_기준값점검.csv·0_데이터검사.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import ds_lib as S

sys.stdout.reconfigure(encoding="utf-8")
M, E, L, T = S.M, S.E, S.L, S.T
p = S.p
t0 = time.time()
CHK, DCHK = [], []


def cagr(r):
    r = r.dropna()
    return (1 + r).prod() ** (252 / len(r)) - 1


mk = M.market("KR")
p(f"=== KR: {mk['U'].index[0].date()} ~ {mk['U'].index[-1].date()}, 종목 {mk['U'].shape[1]}, 수정주가 보정 {mk.get('n_breaks')}")
pp = L.dm_prep(mk, mk["C"].ffill())
ew = L.ew_uni(mk, pp)["ret"]
b = mk["bench"].reindex(ew.index).fillna(0)
ye = (1 + ew).groupby(ew.index.year).prod() - 1
yb = (1 + b).groupby(b.index.year).prod() - 1
CHK.append({"점검": "유니버스 동일가중 연수익(이전 2.14%)", "이번": round(cagr(ew), 4), "기준": 0.0214, "통과": abs(cagr(ew) - 0.0214) < 0.0015})
CHK.append({"점검": "동일가중 − 코스피 연수익 차 평균 / 상관", "이번": round((ye - yb).mean(), 4), "기준": round(ye.corr(yb), 2), "통과": ye.corr(yb) > 0.7})
R2 = pd.DataFrame({"IDX": mk["bench"]}).astype("float64")
st = R2.index[R2.index >= mk["U"].index[0]][0]
res = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=0.0)
direct = cagr(mk["bench"].loc[st:].iloc[1:])
CHK.append({"점검": "코스피 매수 후 보유 엔진 vs 직접", "이번": round(cagr(res["ret"]), 4), "기준": round(direct, 4),
            "통과": abs(cagr(res["ret"]) - direct) < 0.00005})
c = mk["cost"]
res2 = E.backtest(R2.loc[st:], mk["rf"], {st: pd.Series(1.0, index=["IDX"])}, cost=c)
eng_won = ((1 + res["ret"].iloc[0]) - (1 + res2["ret"].iloc[0])) / (1 + res["ret"].iloc[0]) * 1e7
CHK.append({"점검": "1,000만 원 매수 비용(원) 엔진 vs 직접", "이번": round(eng_won), "기준": round(1e7 * c), "통과": abs(eng_won - 1e7 * c) < 1})
CHK.append({"점검": "수정주가 보정 건수(이전 4,088)", "이번": mk["n_breaks"], "기준": 4088, "통과": mk["n_breaks"] == 4088})

U = mk["U"]
Rv = mk["R"].reindex(U.index).where(U)
Rv15 = Rv[Rv.index >= "2015-01-01"]
lim = pd.Series(np.where(Rv15.index < pd.Timestamp("2015-06-15"), 0.15, 0.30), index=Rv15.index)
DCHK.append({"항목": "2015~ 유니버스 안 가격제한폭 초과(+0.5%p 여유)", "값": int((Rv15.abs().gt(lim + 0.005, axis=0)).sum().sum())})
s = Rv15.stack()
DCHK.append({"항목": "2015~ 종목 일간 수익 상위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nlargest(5).items())})
DCHK.append({"항목": "2015~ 종목 일간 수익 하위 5", "값": ", ".join(f"{a.date()} {bb} {v:+.0%}" for (a, bb), v in s.nsmallest(5).items())})
vr = Rv15.std().median()
bs = mk["bench"][mk["bench"].index >= "2015-01-01"].std()
DCHK.append({"항목": "종목 일간 변동성 중앙값 / 코스피 일간 변동성(배수)", "값": f"{vr:.4f} / {bs:.4f} ({vr / bs:.2f}배)"})

# 공시 자료
disc = S.disc_table()
files = sorted(S.LIST.glob("[BI]_*.parquet"))
DCHK.append({"항목": "공시 목록 파일 수(B·I × 유가·코스닥 × 주) / 공시 수(첨부정정 제외)", "값": f"{len(files):,} / {len(disc):,}"})
DCHK.append({"항목": "공시 기간", "값": f"{disc['dt'].min().date()} ~ {disc['dt'].max().date()}"})
DCHK.append({"항목": "점수 분포(+1/0/−1) / 희석 공시 수", "값": f"{(disc['s'] > 0).sum():,} / {(disc['s'] == 0).sum():,} / {(disc['s'] < 0).sum():,} / {int(disc['dil'].sum()):,}"})
yr = disc.groupby(disc["dt"].dt.year).size()
DCHK.append({"항목": "연도별 공시 수", "값": ", ".join(f"{k} {v:,}" for k, v in yr.items())})
inuni = disc["code"].isin(mk["C"].columns).mean()
DCHK.append({"항목": "공시 종목코드가 가격 자료에 있는 비율", "값": f"{inuni:.1%}"})
top = disc.groupby("kind")["s"].agg(["size", "mean"]).sort_values("size", ascending=False).head(15)
DCHK.append({"항목": "많은 공시 15종(건수·점수)", "값": "; ".join(f"{k} {int(r['size']):,}({r['mean']:+.0f})" for k, r in top.iterrows())})

df = S.frame()
DCHK.append({"항목": "표본(주) 수 / 주 수 / 종목 수", "값": f"{len(df):,} / {df['d'].nunique()} / {df['code'].nunique():,}"})
DCHK.append({"항목": "공시 특징: 직전 5거래일 공시 1건 이상인 표본 비율 / 나쁜 공시 / 좋은 공시",
             "값": f"{(df['n5'] > 0).mean():.1%} / {(df['neg5'] > 0).mean():.1%} / {(df['pos5'] > 0).mean():.1%}"})
DCHK.append({"항목": "재무 특징 결측률(%)", "값": ", ".join(f"{k} {df[k].isna().mean() * 100:.1f}" for k in S.FIN)})
DCHK.append({"항목": "다음 5일 수익 분위수 1/50/99% / 결측", "값": ", ".join(f"{v:+.1%}" for v in df["ret5"].quantile([0.01, 0.5, 0.99])) + f" / {df['ret5'].isna().sum():,}"})

# 미래정보 ①: 공시 특징 재계산(무작위 10개 표본일)
rng = np.random.default_rng(0)
cidx = mk["C"].index
mism = tot = 0
for d in rng.choice(df["d"].unique()[30:], 10, replace=False):
    d = pd.Timestamp(d)
    k = cidx.get_loc(d)
    lo = cidx[k - 4]                    # 5거래일 창 시작(그날 포함)
    prev = cidx[k - 5]
    x = disc[(disc["dt"] > prev) & (disc["dt"] <= d)]
    g = df[df["d"] == d].set_index("code")
    cnt = x.groupby("code").size()
    sm = x.groupby("code")["s"].sum()
    for cde in g.index:
        tot += 2
        mism += int(abs(cnt.get(cde, 0) - g.loc[cde, "n5"]) > 1e-9)
        mism += int(abs(sm.get(cde, 0) - g.loc[cde, "s5"]) > 1e-9)
    _ = lo
CHK.append({"점검": "공시 특징(n5·s5) 원자료 재계산 불일치(접수일 ≤ d, 직전 5거래일)", "이번": mism, "기준": 0, "통과": mism == 0, "비고": f"{tot:,}개 비교"})
# 미래정보 ②: 재무 4월 1일 규칙 — 1~3월 표본의 재무가 전년 말 결산을 쓰지 않는지(raw 값 비교로 샘플 확인)
fin = S.fin_features(mk, pd.DatetimeIndex([pd.Timestamp("2020-03-27"), pd.Timestamp("2020-04-03")]))
a = fin[fin["d"] == "2020-03-27"].set_index("code")["lev"]
b2 = fin[fin["d"] == "2020-04-03"].set_index("code")["lev"]
both = a.index.intersection(b2.index)
chg = (a[both] - b2[both]).abs().gt(1e-12).mean()
CHK.append({"점검": "재무: 2020-03-27 → 04-03 사이 부채비율이 바뀐 종목 비율(4월 1일에 새 결산 반영되어야 함)", "이번": round(chg, 3),
            "기준": "> 0.5", "통과": chg > 0.5})
# 미래정보 ③: 학습 t1 vs 검증 시작
bad = 0
d2 = df.dropna(subset=["rk5"]).copy()
d2["t1"] = d2["t1_5"]
for tr, te, y in M.walk_forward(d2["d"], d2["t1"], range(2017, 2027), embargo_days=5, cidx=cidx):
    k = cidx.searchsorted(pd.Timestamp(f"{y}-01-01"))
    bad += int(d2["t1"].values[tr].max() >= cidx[k - 5])
CHK.append({"점검": "학습 표본 마지막 t1 ≥ 검증 해 시작 − 5거래일인 해 수", "이번": bad, "기준": 0, "통과": bad == 0, "비고": "2017~2026"})

for r in CHK:
    p(f"  {r['점검']}: {r['이번']} / {r['기준']} → {'통과' if r['통과'] else '실패'}")
for r in DCHK:
    p(f"  [데이터] {r['항목']}: {r['값']}")
pd.DataFrame(CHK).to_csv(S.OUT / "0_기준값점검.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(DCHK).to_csv(S.OUT / "0_데이터검사.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
