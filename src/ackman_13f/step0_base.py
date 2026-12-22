# -*- coding: utf-8 -*-
"""0단계 (가) 13F 따라 사기: 기준값 점검(규칙 9) → 데이터 검사 → 기본 실행.

기본: A1 전체 복제(13F 평가액 비중) — 13F 공시일 종가에 사서 다음 공시일까지 보유, 비용 편도 0.10%.
비교: A2 동일가중 / A3 상위 3 / A4 상위 5 / 신규 편입만 4분기 보유 / A1 분기말 진입(불가능, 공시 지연 비용 참고) / SPY.
결과: results/0_base_console.txt, 0_base_summary.csv, 0_yearly.csv, 0_book_records.csv, holdings_actions.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ack_lib as A  # noqa: E402

t_start = time.time()
p = A.Out()
A.touch_queue("0단계 기본 실행 중")

T = A.holdings()
T.to_csv(A.RES / "holdings_actions.csv", index=False, encoding="utf-8-sig")
bk = A.books(T)
spy = A.adj("SPY")
rf = A.rf_daily(spy.index)
ff = A.ff6()

# ---------------- 기준값 점검
p("[기준값 점검 — 규칙 9]")
sb = {q: (f, {"SPY": pd.Series({"SPY": 1.0})}, None) for q, (f, b, h) in bk.items()}
r_spy_eng, _ = A.follow(sb, "SPY", cost=0.0)
t0 = pd.Timestamp(bk[min(bk)][0])
s = spy[spy.index >= t0]
direct = (s.iloc[-1] / s.iloc[0]) ** (252 / (len(s) - 1)) - 1
eng = (1 + r_spy_eng).prod() ** (252 / len(r_spy_eng)) - 1
p(f"- SPY 매수 후 보유({t0.date()}~{s.index[-1].date()}) CAGR 직접 {direct:.4%} / 엔진 {eng:.4%} → {'일치' if abs(direct - eng) < 5e-5 else '불일치'}")
one = {min(bk): (t0, {"X": pd.Series({"SPY": 1.0})}, None)}
r1, _ = A.follow(one, "X", cost=0.001, end=t0 + pd.Timedelta(days=10))
r0, _ = A.follow(one, "X", cost=0.0, end=t0 + pd.Timedelta(days=10))
p(f"- 비용 1,000만 원 × 0.10% = 10,000원 / 엔진 {(r0.iloc[0] - r1.iloc[0]) * 1e7:,.0f}원")

# ---------------- 데이터 검사
p("\n[데이터 검사]")
H = pd.read_csv(A.RES / "holdings_stage0.csv", dtype={"cusip": str}, parse_dates=["period", "filed"])
p(f"- 13F 분기 {H['period'].nunique()}개 ({H['period'].min().date()}~{H['period'].max().date()}), 행 {len(H)}, CUSIP {H['cusip'].nunique()}개")
p(f"- 2026Q2부터 운용사(CIK 1336528)는 13F-NT, 보유는 상장 모회사 Pershing Square Inc.(CIK 2026053) 13F-HR에 포함 → 그 표 사용")
p(f"- 운용사 자기 회사·자기 펀드 제외(PS·PSUS): 2026-06 비중 {H[(H.period == '2026-06-30') & H.yf.isin(A.SELF)].value.sum() / H[H.period == '2026-06-30'].value.sum():.1%}, "
  f"2026-09 {H[(H.period == '2026-09-30') & H.yf.isin(A.SELF)].value.sum() / H[H.period == '2026-09-30'].value.sum():.1%}")
lag = (H.groupby("period")["filed"].first() - H.groupby("period")["filed"].first().index).dt.days
p(f"- 공시 지연(분기말→공시일) 일수: 중앙 {lag.median():.0f}일, 최소 {lag.min()}일, 최대 {lag.max()}일")
p(f"- 분기별 보유 종목 수(자기 회사 제외): 평균 {T[T.shares > 0].groupby('period').size().mean():.1f}, 최소 {T[T.shares > 0].groupby('period').size().min()}, 최대 {T[T.shares > 0].groupby('period').size().max()}")
p(f"- 행동 수: {T['action'].value_counts().to_dict()}")
sp = T[T["split"] > 1][["period", "yf", "split"]]
p(f"- 분할로 본 주식수 보정 {len(sp)}건: " + ", ".join(f"{r.yf} {r.period.date()} {int(r.split)}:1" for r in sp.itertuples()))
# 티커 확인: 13F 가격(평가액/주식수) vs 야후 종가(분할 반영값) 비율
chk = []
for r in T[(T.shares > 0) & T.yf.notna()].itertuples():
    d = A.px(r.yf)
    if d is None:
        continue
    c = d["close"][:r.period]
    if len(c) == 0 or (r.period - c.index[-1]).days > 7:
        chk.append((r.yf, r.period, np.nan))
        continue
    chk.append((r.yf, r.period, (r.value / r.shares) / c.iloc[-1]))
C = pd.DataFrame(chk, columns=["yf", "period", "ratio"])
bad = C[(C.ratio.isna()) | ((C.ratio / C.ratio.round().clip(lower=1) - 1).abs() > 0.05) & ((C.ratio - 1).abs() > 0.05)]
p(f"- 티커 확인(13F 가격 ÷ 야후 종가, 분할 전이면 정수배): 표본 {len(C)}건, 1±5% {((C.ratio - 1).abs() <= 0.05).mean():.0%}, "
  f"정수배(분할 전) {(((C.ratio / C.ratio.round().clip(lower=1) - 1).abs() <= 0.05) & (C.ratio.round() >= 2)).mean():.0%}, 어긋남·시세 없음 {len(bad)}건")
if len(bad):
    p("  어긋남: " + ", ".join(f"{r.yf} {r.period.date()} {r.ratio:.2f}" for r in bad.itertuples()))
C.to_csv(A.RES / "0_ticker_check.csv", index=False, encoding="utf-8-sig")

# ---------------- 기본 실행
p("\n[기본 실행: 공시일 종가 진입, 다음 공시일까지 보유, 비용 편도 0.10%]")
names = ["A1 전체 복제(평가액 비중)", "A2 동일가중", "A3 상위 3", "A4 상위 5"]
CUR, ROWS, RECS = {}, [], []
for nm in names:
    for sk, lab in [("filed", "공시일"), ("period", "분기말(불가능·참고)")]:
        if sk == "period" and nm != "A1 전체 복제(평가액 비중)":
            continue
        r, rec = A.follow(bk, nm, sk)
        CUR[f"{nm}|{lab}"] = r
        rec["book"], rec["start"] = nm, lab
        RECS.append(rec)
nb = A.new_buy_books(T, 4)
r, rec = A.follow(nb, "신규", "filed")
CUR["A5 신규 편입만 4분기 보유|공시일"] = r
rec["book"], rec["start"] = "A5 신규 편입만 4분기 보유", "공시일"
RECS.append(rec)
R0 = pd.concat(RECS)
R0.to_csv(A.RES / "0_book_records.csv", index=False, encoding="utf-8-sig")
start = min(v.index[0] for v in CUR.values())
spr = spy.pct_change()[start:].dropna()
CUR["SPY"] = spr
for k, r in CUR.items():
    rec = R0[(R0.book + "|" + R0.start) == k] if k != "SPY" else None
    yrs = len(r) / 252
    for seg in A.SEG:
        x = A.seg_slice(r, seg)
        m = A.metrics(x, rf, spr)
        if not m:
            continue
        if seg == "2025 제외":
            m.update(A.ff_alpha(x, ff))
        else:
            m.update(A.ff_alpha(x, ff, *A.SEG[seg]))
        if rec is not None and seg == "전체":
            m["회전율"] = rec["turnover"].sum() / yrs / 2
            m["거래 수"] = rec["trades"].sum()
            m["SPY 대체 비중 평균"] = rec["spy_sub"].mean()
        ROWS.append(dict(전략=k, 구간=seg, **m))
S = pd.DataFrame(ROWS)
S.to_csv(A.RES / "0_base_summary.csv", index=False, encoding="utf-8-sig")
for k in CUR:
    p(f"\n{k}")
    for seg in A.SEG:
        row = S[(S.전략 == k) & (S.구간 == seg)]
        if len(row):
            p(f"  {seg:14s} " + A.fmt_row(row.iloc[0].to_dict()))
# SPY 대체 비중(시세 없는 종목)
rA = R0[(R0.book == names[0]) & (R0.start == "공시일")].copy()
rA["year"] = pd.to_datetime(rA["t0"]).dt.year
p("\n[시세 없는 종목(상장폐지·피인수) → SPY 대체 비중, A1 공시일]")
p("  " + ", ".join(f"{int(y)} {v:.0%}" for y, v in rA.groupby("year")["spy_sub"].mean().items()))
miss_names = T[(T.shares > 0) & T.yf.isna()].groupby("name").agg(first=("period", "min"), last=("period", "max"), wmax=("weight", "max"))
p("  해당 종목: " + "; ".join(f"{n} {r['first'].date()}~{r['last'].date()} 최대 비중 {r['wmax']:.0%}" for n, r in miss_names.iterrows()))
# 데이터 검사: 일간 상·하위, 변동성 배수, 보유 종목 ±50%
r = CUR[f"{names[0]}|공시일"]
p("\n[A1 공시일 포트 데이터 검사]")
p("  일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nlargest(5).items()))
p("  일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in r.nsmallest(5).items()))
p(f"  변동성/SPY 배수 {r.std() / spr.reindex(r.index).std():.2f}")
held = sorted(set(T.loc[T.shares > 0, "yf"].dropna()) - A.SELF)
big = []
for t in held:
    a = A.adj(t)
    if a is None:
        continue
    rr = a.pct_change()[start:]
    big += [(t, d.date(), v) for d, v in rr[rr.abs() >= 0.5].items()]
p(f"  보유 종목({len(held)}개) 일간 ±50% 이상 {len(big)}건 " + ", ".join(f"{t} {d} {v:+.0%}" for t, d, v in big[:10]))
Y = A.yearly(CUR)
Y.to_csv(A.RES / "0_yearly.csv", encoding="utf-8-sig")
p("\n연도별:\n" + Y.apply(lambda c: c.map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")).to_string())
pd.DataFrame(CUR).to_pickle(A.WORK / "ret0.pkl")
p(f"\n소요 {time.time() - t_start:.0f}s")
p.save("0_base_console.txt")
A.touch_queue("0단계(기본)까지")
A.log("0단계 완료(13F 따라 사기 기본) → results/0_base_console.txt")
