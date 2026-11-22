# -*- coding: utf-8 -*-
"""1·2부: 나스닥100 레버리지 적립식 주장 그대로 재현 (1990~2026)

python run_video.py → results/v_*.csv
영상 조건 그대로: 나스닥100 지수로 1·2·3배 합성, 매달 50만 원 10년 적립, 1990-01부터 한 달씩 민 모든 10년 구간,
현금 구간은 단기 국채 금리, 환율 무시(원화 = 달러처럼), 이동평균은 지수 차트에 적용.
영상에 없는 우리 조건: 편도 0.1%, 레버리지 차입비용(단기금리 + 0.4%)과 보수.
체결: 신호 당일 종가 체결이 기본(core.nav lag=1: 그날 종가로 정하고 그 종가에 사고팜, 다음 날 수익부터 반영).
한국에서 미국 장 마감을 보고 다음 미국 장 종가에 사는 현실적인 경우(lag=2)는 민감도로.
"""
import numpy as np
import pandas as pd

import core as C
import data

D = data.load()
OUT = data.HERE / "results"
OUT.mkdir(exist_ok=True)
f = data.index_frame(D, "^NDX", "QQQ", data.DIV_BEFORE_QQQ)
R = {L: data.synth(f, L) for L in (1, 2, 3)}
rc = data.cash_ret(f)
NAME = {1: "1배(QQQ)", 2: "2배(QLD)", 3: "3배(TQQQ)"}
LO = pd.Timestamp("1990-01-02")


def single(L, w):
    return C.nav(pd.DataFrame({L: w}), pd.DataFrame({L: R[L]}), rc)


def money(x):
    return round(x / 1e4)  # 만 원


rows = []
# ---------------------------------------------------------------- 실험 ②: 브레이크 없는 적립
dists = {}
for L in (1, 2, 3):
    r, _ = single(L, pd.Series(1.0, index=f.index))
    dd = C.dca_windows(r, f.index)
    dists[L] = dd
    rows.append({"실험": "② 무조건 적립", "상품": NAME[L], "규칙": "브레이크 없음", **C.dist(dd), **C.lump_metrics(r, rc, lo=LO)})
# 차입비용을 빼먹으면? (영상 숫자가 이 실수에서 나왔는지 확인)
for L in (2, 3):
    rr = L * (f["r"].fillna(0) + f["div"]) - data.FEE[L] / 252
    r, _ = C.nav(pd.DataFrame({L: pd.Series(1.0, index=f.index)}), pd.DataFrame({L: rr}), rc)
    rows.append({"실험": "② 참고: 차입비용 빼먹은 합성", "상품": NAME[L], "규칙": "브레이크 없음", **C.dist(C.dca_windows(r, f.index)),
                 **C.lump_metrics(r, rc, lo=LO)})

# ---------------------------------------------------------------- 실험 ③: 브레이크 20종 (레버리지 2·3배)
B3, _ = C.brakes(f, own=(1 + R[3]).cumprod())
B2, _ = C.brakes(f, own=(1 + R[2]).cumprod())
for L, B in ((2, B2), (3, B3)):
    for nm, w in B.items():
        w = w.fillna(0)
        r, Wl = single(L, w)
        dd = C.dca_windows(r, f.index)
        rows.append({"실험": "③ 브레이크", "상품": NAME[L], "규칙": nm, **C.dist(dd), **C.lump_metrics(r, rc, Wl, lo=LO)})
        if nm in ("250일선", "200일선", "50일선 > 200일선", "52주 고점 −15% 이내"):
            b = C.dca_mode_b(R[L], rc, w)
            rows.append({"실험": "③ 브레이크 · 재진입 방식 B", "상품": NAME[L], "규칙": nm, **C.dist(b)})
v = pd.DataFrame(rows)
v.to_csv(OUT / "v_main.csv", index=False, encoding="utf-8-sig")
print("본 실험 완료", flush=True)

# ---------------------------------------------------------------- 파라미터 이동 (3배)
sw = []
for n in range(100, 401, 10):
    w = (f["c"] > C.sma(f["c"], n)).astype(float).where(C.sma(f["c"], 400 if n > 300 else 300).notna(), 0).fillna(0)
    r, Wl = single(3, w)
    sw.append({"종류": "이동평균 일수", "값": n, **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, Wl, lo=LO)})
dd = C.dd52(f["c"])
for th in range(5, 31):
    w = (dd > -th / 100).astype(float).where(C.sma(f["c"], 300).notna(), 0).fillna(0)
    r, Wl = single(3, w)
    sw.append({"종류": "52주 고점 대비 낙폭 한도(%)", "값": th, **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, Wl, lo=LO)})
for lng in (100, 150, 200, 250, 300):
    for sh in (20, 50, 100):
        if sh >= lng:
            continue
        w = (C.sma(f["c"], sh) > C.sma(f["c"], lng)).astype(float).where(C.sma(f["c"], 300).notna(), 0).fillna(0)
        r, Wl = single(3, w)
        sw.append({"종류": f"이평선 배열 {sh}일 > 장기선", "값": lng, **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, Wl, lo=LO)})
for vx in (20, 25, 30, 35, 40):
    w = (~(f["VIX"] >= vx)).astype(float).where(C.sma(f["c"], 300).notna(), 0).fillna(0)
    r, Wl = single(3, w)
    sw.append({"종류": "VIX 단독 한도", "값": vx, **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, Wl, lo=LO)})
pd.DataFrame(sw).to_csv(OUT / "v_sweep.csv", index=False, encoding="utf-8-sig")
print("파라미터 완료", flush=True)

# ---------------------------------------------------------------- 체결 시점·비용 민감도 (250일선, 3배)
sens = []
w250 = B3["250일선"].fillna(0)
for lag in (0, 1, 2):
    for cost in (0.0, 0.001, 0.002):
        r, Wl = C.nav(pd.DataFrame({3: w250}), pd.DataFrame({3: R[3]}), rc, lag=lag, cost=cost)
        sens.append({"체결": {0: "미래정보(그날 수익을 보고 결정, 잘못된 방식)", 1: "신호 당일 종가 체결(기본)", 2: "다음 날 종가 체결"}[lag], "편도 비용": cost,
                     **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, Wl, lo=LO)})
pd.DataFrame(sens).to_csv(OUT / "v_sensitivity.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 연도별: 250일선 브레이크 vs 그냥 보유 (3배)
r_hold, _ = single(3, pd.Series(1.0, index=f.index))
r_b, _ = single(3, w250)
yr = pd.DataFrame({"3배 보유": (1 + r_hold[r_hold.index >= LO]).groupby(r_hold.index[r_hold.index >= LO].year).prod() - 1,
                   "3배 + 250일선": (1 + r_b[r_b.index >= LO]).groupby(r_b.index[r_b.index >= LO].year).prod() - 1,
                   "1배 보유": (1 + R[1][R[1].index >= LO]).groupby(R[1].index[R[1].index >= LO].year).prod() - 1})
yr.to_csv(OUT / "v_yearly.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 고점 거치식 1,000만 원 (2000-03 고점, 2021-11 고점)
ev = []
for peak in ("2000-03-10", "2021-11-19"):
    p = pd.Timestamp(peak)
    for nm, r in [("3배 보유", r_hold), ("3배 + 250일선", r_b)]:
        e = 1e7 * (1 + r[r.index > p]).cumprod()
        low = e.min()
        y3 = e[e.index <= p + pd.DateOffset(years=3)].iloc[-1]
        back = e[(e.index > e.idxmin()) & (e >= 1e7)]
        ev.append({"투자일": peak, "규칙": nm, "바닥 잔고(만 원)": money(low), "바닥 날짜": e.idxmin().date(),
                   "3년 뒤(만 원)": money(y3), "2026-11 잔고(만 원)": money(e.iloc[-1]),
                   "원금 회복일": back.index[0].date() if len(back) else "미회복"})
pd.DataFrame(ev).to_csv(OUT / "v_peak_events.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 3단 감속(트라이팟)
RR = pd.DataFrame({1: R[1], 2: R[2], 3: R[3]})
tp = []
for buf in ("hold", "half"):
    for lag in (1, 2):
        W, st = C.tripod(f, buf=buf)
        W = W.fillna(0)
        r, Wl = C.nav(W, RR, rc, lag=lag)
        lev = (Wl * pd.Series([1, 2, 3], index=[1, 2, 3])).sum(axis=1)
        m = C.lump_metrics(r, rc, lo=LO)
        # 감속·현금 전환 횟수와 '헛수고' 비율: 3배에서 내려온 날부터 다시 3배로 돌아갈 때까지 3배 보유가 더 나았으면 헛수고
        s = lev[lev.index >= LO]
        down = s.index[(s.shift(1) == 3) & (s < 3)]
        wasted = 0
        for dday in down:
            back = s[(s.index > dday) & (s == 3)]
            end = back.index[0] if len(back) else s.index[-1]
            seg = (r.index > dday) & (r.index <= end)
            if (1 + r[seg]).prod() < (1 + R[3][seg]).prod():
                wasted += 1
        dca = C.dca_windows(r, f.index)
        row = {"구간 처리": {"hold": "−5~+1% 직전 상태 유지", "half": "−5~+1% 1.5배"}[buf],
               "체결": "신호 당일 종가" if lag == 1 else "다음 날 종가", **C.dist(dca), **m,
               "평균 레버리지": s.mean(), "3배 비중": (s == 3).mean(), "현금 비중": (s == 0).mean(),
               "감속·현금 전환 횟수": len(down), "헛수고 횟수": wasted}
        if buf == "hold" and lag == 1:
            tx = C.dca_after_tax(W, RR, rc)
            row.update({f"세후 {k}": v for k, v in C.dist(tx).items() if k in ("중간값", "하위 10%", "최악", "원금 미달 확률")})
            pd.DataFrame({"날짜": s.index, "레버리지": s.values}).to_csv(OUT / "v_tripod_lev.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({"3단 감속": (1 + r[r.index >= LO]).cumprod(), "3배 보유": (1 + r_hold[r_hold.index >= LO]).cumprod(),
                          "3배 + 250일선": (1 + r_b[r_b.index >= LO]).cumprod(),
                          "1배 보유": (1 + R[1][R[1].index >= LO]).cumprod()}).to_csv(OUT / "v_equity.csv", encoding="utf-8-sig")
        tp.append(row)
# 파라미터 앞뒤로
for k, vals in {"vix_hi": (24, 28, 32), "vix_lo": (15, 18, 21), "dd_lim": (-0.06, -0.09, -0.12, -0.15), "ma": (200, 250, 300)}.items():
    for vv in vals:
        W, st = C.tripod(f, **{k: vv})
        r, Wl = C.nav(W.fillna(0), RR, rc)
        tp.append({"구간 처리": f"민감도 {k}={vv}", "체결": "신호 당일 종가", **C.dist(C.dca_windows(r, f.index)), **C.lump_metrics(r, rc, lo=LO)})
pd.DataFrame(tp).to_csv(OUT / "v_tripod.csv", index=False, encoding="utf-8-sig")
print("3단 감속 완료", flush=True)

# ---------------------------------------------------------------- 세후 (방식 A): 주요 규칙
tx = []
for L in (2, 3):
    for nm in ("브레이크 없음", "200일선", "250일선", "50일선 > 200일선", "52주 고점 −15% 이내"):
        w = pd.Series(1.0, index=f.index) if nm == "브레이크 없음" else (B3 if L == 3 else B2)[nm].fillna(0)
        d_ = C.dca_after_tax(pd.DataFrame({L: w}), pd.DataFrame({L: R[L]}), rc)
        tx.append({"상품": NAME[L], "규칙": nm, **C.dist(d_), "평균 세금(만 원)": money(d_["세금"].mean())})
pd.DataFrame(tx).to_csv(OUT / "v_after_tax.csv", index=False, encoding="utf-8-sig")
print("세후 완료", flush=True)

# ---------------------------------------------------------------- 실험 ①: 1배 적립 매수 타이밍
c, o = f["c"], f["o"]
eq1 = (1 + R[1]).cumprod()
idx = f.index
ms = pd.DatetimeIndex(C.month_starts(idx))
pos = {d: i for i, d in enumerate(idx)}
mon = pd.Series(idx, index=idx).groupby([idx.year, idx.month])
first_day = mon.first()
min_day = c.groupby([idx.year, idx.month]).idxmin()
max_day = c.groupby([idx.year, idx.month]).idxmax()
sma200, vix, rs = C.sma(c, 200), f["VIX"], C.rsi(c)
rcum = (1 + rc).cumprod()


def plan_value(buys, end):
    """buys: [(날짜, 금액)] 1배 매수 → end 평가"""
    return sum(a * eq1.loc[end] / eq1.loc[d] for d, a in buys)


def wait_value(cond, start, end, months_list):
    """조건이 참이 될 때까지 납입금을 현금에 모았다가 조건 날 한꺼번에 매수(이후 계속 보유)"""
    v, pend = 0.0, []
    cnd = cond[(cond.index >= start) & (cond.index <= end)]
    trig = cnd[cnd].index
    for d in months_list:
        pend.append(d)
        nxt = trig[trig >= d]
        if len(nxt) and nxt[0] < end:
            bd = nxt[0]
            v += C.MONTHLY * rcum.loc[bd] / rcum.loc[d] * eq1.loc[end] / eq1.loc[bd]
        else:
            v += C.MONTHLY * rcum.loc[end] / rcum.loc[d]
    return v


e1 = []
for i in range(len(ms) - C.MONTHS):
    mm = ms[i:i + C.MONTHS]
    end = ms[i + C.MONTHS]
    keys = [(d.year, d.month) for d in mm]
    base = plan_value([(d, C.MONTHLY) for d in mm], end)
    row = {"시작": mm[0], "월초 종가 매수(기준)": base}
    # 시가 매수: 그날 시가에 사면 종가 대비 (종가 ÷ 시가)만큼 더 받음
    row["월초 시가 매수"] = sum(C.MONTHLY * (c.loc[d] / o.loc[d] if o.loc[d] > 0 else 1) * eq1.loc[end] / eq1.loc[d] for d in mm)
    row["매월 최저가 날 매수"] = plan_value([(min_day.loc[k], C.MONTHLY) for k in keys], end)
    row["매월 최고가 날 매수"] = plan_value([(max_day.loc[k], C.MONTHLY) for k in keys], end)
    for g, nm in ((3, "3개월 모아 한 번에"), (12, "1년 모아 한 번에")):
        val = 0.0
        for j in range(0, C.MONTHS, g):
            grp = mm[j:j + g]
            bd = grp[-1]  # 모은 마지막 달 납입일에 한꺼번에 매수, 모으는 동안은 현금 이자
            cash = sum(C.MONTHLY * rcum.loc[bd] / rcum.loc[d] for d in grp)
            val += cash * eq1.loc[end] / eq1.loc[bd]
        row[nm] = val
    wk = []
    for d in mm:
        days = f.index[(f.index >= d) & (f.index < d + pd.Timedelta(days=28))]
        picks = [days[min(j * 5, len(days) - 1)] for j in range(4)]
        wk += [(p, C.MONTHLY / 4) for p in picks]
    row["주 1회 4분할"] = plan_value(wk, end)
    row["200일선 아래로 떨어질 때까지 대기"] = wait_value(c < sma200, mm[0], end, mm)
    row["VIX 25 넘을 때까지 대기"] = wait_value(vix > 25, mm[0], end, mm)
    row["RSI 30 이하 될 때까지 대기"] = wait_value(rs <= 30, mm[0], end, mm)
    e1.append(row)
E1 = pd.DataFrame(e1)
E1.to_csv(OUT / "v_exp1_windows.csv", index=False, encoding="utf-8-sig")
s1 = []
for col in E1.columns[2:]:
    rel = E1[col] / E1["월초 종가 매수(기준)"] - 1
    s1.append({"방법": col, "기준 대비 중간값": rel.median(), "기준 대비 평균": rel.mean(), "기준보다 나은 구간 비율": (rel > 0).mean()})
pd.DataFrame(s1).to_csv(OUT / "v_exp1.csv", index=False, encoding="utf-8-sig")
print("전부 완료")
