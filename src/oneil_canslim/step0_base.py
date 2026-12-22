# -*- coding: utf-8 -*-
"""0단계: 기준값 점검(규칙 9) → 재무 자료 점검 → 기본 CAN SLIM 백테스트 → 데이터 검사"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_lib as L  # noqa: E402

E, D = L.E, L.D
t0 = time.time()
OUT = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


L.touch_queue("0단계 시작")
KR, US = L.ctx("KR"), L.ctx("US")
p(f"[자료] 한국 {KR['c'].shape} {KR['c'].index[0].date()}~{KR['end'].date()} / 미국 {US['c'].shape} {US['c'].index[0].date()}~{US['end'].date()}  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- 1) 기준값 점검
p("\n[기준값 점검]")
nb = len(KR["breaks"])
p(f"- 국내 수정주가 단절 보정 {nb:,}건 (이전 항목 기록 4,088건)")
rb = [t for t in KR["rebal"] if t >= pd.Timestamp("2001-01-01")]
bt, _ = L.run(KR, L.ew_universe(KR, rb), name="시총500 동일가중")
ew = bt["ret"]
k = KR["bench"].reindex(ew.index)
ya = (1 + ew).groupby(ew.index.year).prod() - (1 + k).groupby(k.index.year).prod()
p(f"- 시총 상위 500 동일가중 vs 코스피: 일수익 상관 {ew.corr(k):.3f}, 연수익 차이 평균 {ya.mean():+.1%}p (이전 기록 0.844, −3.8%p)")
spy = D.load_spy()
spy = spy[spy.index >= "2000-01-01"]
rs = spy.pct_change().fillna(0.0)
R1 = pd.DataFrame({"SPY": rs})
rf0 = pd.Series(0.0, index=R1.index)
b1 = E.backtest(R1, rf0, {R1.index[0]: pd.Series({"SPY": 1.0})}, cost=0.0)
yrs = (len(R1) - 1) / 252
direct = (spy.iloc[-1] / spy.iloc[0]) ** (1 / yrs) - 1
eng = (1 + b1["ret"]).prod() ** (252 / len(b1["ret"])) - 1
p(f"- SPY 매수 후 보유 CAGR 직접 {direct:.4%} / 엔진 {eng:.4%} → {'일치' if abs(direct - eng) < 5e-5 else '불일치'} (이전 기록 8.1470%)")
R2 = pd.DataFrame({"X": np.zeros(30)}, index=pd.bdate_range("2020-01-01", periods=30))
b2 = E.backtest(R2, pd.Series(0.0, index=R2.index), {R2.index[0]: pd.Series({"X": 1.0})}, cost=0.0025)
cost_won = -b2["ret"].iloc[0] * 1e7
p(f"- 비용 1,000만 원 × 0.25% = 25,000원 / 엔진 {cost_won:,.0f}원 → {'일치' if abs(cost_won - 25000) < 1 else '불일치'}")

# ---------------------------------------------------------------- 2) 재무 자료 점검
p("\n[재무 자료 점검]")
Q = L.F.kr_quarterly()
p(f"- 한국 분기 순이익: {len(Q):,}행, 12월 결산 {Q['code'].nunique():,}종목, 분기말 {Q['pend'].min().date()}~{Q['pend'].max().date()}, "
  f"접수일이 법정 기한보다 늦어 기한으로 바꾼 비율 {(Q['rcept'] > Q['avail']).mean():.1%}")
for q_ in (1, 2, 3, 4):
    lag = (Q.loc[Q['q'] == q_, 'avail'] - Q.loc[Q['q'] == q_, 'pend']).dt.days
    p(f"  {q_}분기 사용 가능일 − 분기말 중앙값 {lag.median():.0f}일(최대 {lag.max():.0f})")
UQ = L.F.us_quarterly()
lag = (UQ["avail"] - UQ["pend"]).dt.days
p(f"- 미국 분기 순이익: {len(UQ):,}행 {UQ['code'].nunique():,}종목, 3개월 직접 {int((UQ['src'] == '3M').sum()):,} / 4분기 계산 {int((UQ['src'] == 'FY-9M').sum()):,}, "
  f"사용 가능일 − 분기말 중앙값 {lag.median():.0f}일, 미래 날짜 분기말(오류) {(UQ['pend'] >= UQ['avail']).sum()}건 제외")
# 표본 점검: 삼성전자 2024 분기
s = Q[(Q["code"] == "005930") & (Q["fy"] == 2024)][["q", "ni", "avail"]]
p("- 표본 삼성전자 2024 분기 순이익(조 원): " + ", ".join(f"{int(r.q)}Q {r.ni / 1e12:.2f}(사용 {r.avail.date()})" for r in s.itertuples()))
a = UQ[(UQ["code"] == "AAPL") & (UQ["pend"].dt.year == 2024)]
p("- 표본 AAPL 2024 분기말 순이익(십억 달러): " + ", ".join(f"{r.pend.date()} {r.ni / 1e9:.2f}({r.src}, 사용 {r.avail.date()})" for r in a.itertuples()))

# ---------------------------------------------------------------- 3) 기본 실행
p("\n[기본 CAN SLIM] (신호 = 리밸런싱 전날 종가, 체결 = 월말 종가)")
rows, rets, npass_all = [], {}, {}
cases = [("KR", KR, "KR", L.DEF["use"]), ("KR_LONG", KR, "KR_LONG", ("A", "N", "S", "L", "M")), ("US", US, "US", L.DEF["use"])]
for key, c, sk, use in cases:
    rb = L.rebal_from(c, sk)
    P = {"use": use}
    cond, rsp, U = L.conditions(c, rb, P)
    W, npass = L.select(c, rb, P, cond, rsp, U)
    bt, m = L.run(c, W, name=f"{key} CAN SLIM")
    rets[key] = bt["ret"]
    npass_all[key] = npass
    # 조건별 통과율(유니버스 대비)
    rate = {}
    for kk in use:
        if kk == "M":
            rate[kk] = float(cond["M"].mean())
            continue
        v = [cond[kk].loc[t].reindex(U[t]).fillna(False).astype(bool).mean() for t in rb]
        rate[kk] = float(np.mean(v))
    # 벤치: 유니버스 동일가중·지수
    bew, mew = L.run(c, L.ew_universe(c, rb), name=f"{key} 유니버스 동일가중")
    bi = c["bench"].reindex(bt["ret"].index)
    mi = E.metrics(bi, c["rf_d"], c["bench"], name=f"{key} {c['bench_name']}")
    for mm in (m, mew, mi):
        mm["구분"] = key
        rows.append(mm)
    rets[key + "_EW"] = bew["ret"]
    p(f"\n{key} ({rb[0].date()}~{c['end'].date()}, 리밸런싱 {len(rb)}회)")
    p("  조건 통과율: " + ", ".join(f"{kk} {v:.1%}" for kk, v in rate.items()) + f" | 전부 통과 평균 {npass.mean():.1f}종목(중앙 {npass.median():.0f}, 0개인 달 {(npass == 0).mean():.0%})")
    p("  전략  " + L.fmt(m))
    p("  동일가중 " + L.fmt(mew))
    p("  지수  " + L.fmt(mi))
    # 데이터 검사
    r = bt["ret"]
    top5 = r.nlargest(5)
    bot5 = r.nsmallest(5)
    p("  포트 일간 상위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in top5.items()))
    p("  포트 일간 하위 5일: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in bot5.items()))
    vr = r.std() / bi.std()
    p(f"  변동성/지수 배수 {vr:.2f}")
    # 보유 종목의 가격제한폭 초과(한국) / ±80% 이상(미국)
    held = sorted(set().union(*[set(w.index) for w in W.values()]))
    rr = c["r"].loc[r.index, held] if held else pd.DataFrame()
    if c["name"] == "한국" and len(held):
        lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)
        over = (rr.abs().values > lim[:, None] + 0.005).sum()
        p(f"  보유 후보 종목({len(held)}개) 일간 수익 가격제한폭 초과 {int(over)}건")
    elif len(held):
        p(f"  보유 후보 종목({len(held)}개) 일간 ±50% 이상 {int((rr.abs() >= 0.5).sum().sum())}건 (±80% 이상은 로드 때 0 처리, 전체 {US.get('nbad', 'nan')}건)")

M = pd.DataFrame(rows)
M.to_csv(L.RES / "0_base_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(rets).to_pickle(L.WORK / "ret0.pkl")
pd.DataFrame(npass_all).to_csv(L.RES / "0_npass.csv", encoding="utf-8-sig")
Y = E.yearly({k: v for k, v in rets.items()})
Y.to_csv(L.RES / "0_yearly.csv", encoding="utf-8-sig")
p("\n연도별(기본):")
p(Y.applymap(lambda x: f"{x:+.1%}" if pd.notna(x) else "").to_string())
p(f"\n소요 {time.time() - t0:.0f}s")
(L.RES / "0_base_console.txt").write_text("\n".join(OUT), encoding="utf-8")
L.touch_queue("0단계(기본)까지")
L.log("0단계 완료: 기준값 점검·재무 점검·기본 실행 → results/0_base_console.txt")
