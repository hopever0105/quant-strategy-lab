# -*- coding: utf-8 -*-
"""추가 검증(명세 '추가 검증' 절, 2026-11-23 추가분) - 2/3 실행

A. 적립식 가중 매수
   - 매달 첫 거래일에 2(단위 금액)씩 들어온다. 1은 바로 매수, 1은 예비 현금(DFF 이자)으로 쌓는다.
   - 신호일(공포탐욕 ≤ 15 또는 VIX÷VIX3M 역전 해소) 다음 거래일 종가에 예비 현금에서 추가 매수.
     '2배' = 신호 한 번에 1단위 추가, '3배' = 2단위 추가(예비 현금 범위 안). 신호는 20거래일에 한 번만 인정.
   - 비교 기준: 같은 돈(매달 2)을 바로 전부 넣는 단순 적립식, 매달 1만 넣고 1은 현금으로 두는 판.
   - 지표: 최종 자산, 돈 가중 수익률(IRR, 연), 일간 수익(입금 제외) 샤프, 자산 최대 낙폭.
B. 레버리지 전환
   - 평소 1배 보유. 첫 10 도달(25 위→10 아래) 뒤 '무장' 상태가 되면 1배 유지,
     확인 신호(VIX÷VIX3M 역전 해소 = 비율이 1 위에서 1 아래로 / 또는 종가가 20일선 위로) 나오면 2배·3배로 전환.
   - 전환 뒤 252거래일이 지나거나 공포탐욕 75 초과(탐욕)면 1배로 복귀.
   - 비교: 1배 보유, 3배 보유, 10 도달 즉시 3배 전환.
C. 선행 공포지수
   - 4요소(VIX 기간구조 VIX÷VIX3M, 신용 금리차 20일 변화, 풋/콜 5일 평균, 52주 신고가−신저가) 1년 백분위 평균.
     풋/콜은 2019-10에 끝나므로 전 기간판은 3요소(풋/콜 제외), 2007~2019판은 4요소.
   - 바닥 선행성: S&P500 고점 대비 15% 이상 하락 구간의 바닥(최저 종가)마다, 바닥 전 120거래일 안에서 각 지수가 가장 낮았던 날과
     바닥 사이 거래일 수(양수 = 지수가 먼저 바닥), 그리고 바닥 당일 지수 값.
   - 첫 10 도달 이벤트 성과(6개월 추가 하락, 12개월 수익) 재구성 공포탐욕 vs 선행지수.
D. 시장 폭 대용: 동일가중(RSP) ÷ 시총가중(SPY) 비율이 50일 평균 아래면 '폭 약화'.
   us_price 에 시가총액(상장주식수)이 없어 개별 종목으로 시총가중을 만들 수 없음 → us_price 안의 RSP·SPY 수정종가 사용(실제 ETF라 생존편향 없음).
   ① 체크리스트 1번(상승−하락 누적선)을 이것으로 바꾼 판 ② 5개 조건 중 3개 이상판 비교. 월 판단, 편도 0.05%.
모든 신호는 그날 종가 확정 → 다음 거래일 진입. 기간 2007-01 ~ 2026-11-17.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import data  # noqa: E402
from fg_index import pct_rank  # noqa: E402
from step10_checklist import conditions, monthly  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
START = "2007-01-01"


def lev_ret(r, dff, L):
    """L배 합성 일수익: L×r − 연 0.95%/252 − (L−1)×DFF(전날)/252. L=1이면 그대로."""
    if L == 1:
        return r
    return L * r - C.FEE3 / 252 - (L - 1) * dff.shift(1) / 100 / 252


def dedupe(dates, idx, gap=20):
    out, last = [], -10**9
    for d in sorted(dates):
        i = idx.get_loc(d)
        if i - last >= gap:
            out.append(d)
            last = i
    return pd.DatetimeIndex(out)


def resolve_dates(ratio):
    """VIX÷VIX3M 역전 해소일: 전날 > 1, 오늘 < 1"""
    r = ratio.dropna()
    return r.index[(r.shift(1) > 1) & (r < 1)]


def irr(flows, final, days):
    """flows: [(경과일, 금액)] 입금, final: 마지막 자산. 연 IRR (이분법)"""
    T = days

    def npv(rate):
        return sum(-a * (1 + rate) ** ((T - t) / 252) for t, a in flows) + final

    lo, hi = -0.9, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ------------------------------------------------------------------ A
def weighted_dca(px, dff, sig_entry, extra_units, start=START, reserve_share=1.0):
    p = px.loc[start:].dropna()
    idx = p.index
    mf = set(idx[~idx.to_period("M").duplicated()])
    rate = dff.shift(1).reindex(idx).fillna(0) / 100 / 252
    sig = set(sig_entry)
    sh = cash = 0.0
    eq, flows, pr = [], [], []
    for k, d in enumerate(idx):
        cash *= (1 + rate.loc[d])
        inflow = 0.0
        if d in mf:
            inflow = 1.0 + reserve_share
            sh += 1.0 / p.loc[d]
            cash += reserve_share
            flows.append((k, inflow))
        if d in sig and extra_units > 0 and cash > 0:
            amt = min(cash, extra_units)
            sh += amt / p.loc[d]
            cash -= amt
        eq.append(sh * p.loc[d] + cash)
        pr.append(inflow)
    eq = pd.Series(eq, idx)
    inflow = pd.Series(pr, idx)
    r = (eq - inflow) / eq.shift(1) - 1
    return eq, r.iloc[1:], flows


def part_a(us, fg, ratio, lines):
    rows = []
    sig_fg15 = fg.index[fg <= 15]
    sig_res = resolve_dates(ratio)
    signals = {"공포탐욕 ≤ 15": sig_fg15, "VIX 역전 해소": sig_res,
               "둘 중 하나": sig_fg15.union(sig_res)}
    assets = {"S&P500": us["spx"].ffill(), "나스닥100": us["ndx"].ffill()}
    curves = {}
    for an, px in assets.items():
        idx = px.loc[START:].dropna().index
        T = len(idx) - 1
        base_eq, base_r, base_f = weighted_dca(px, us["DFF"], [], 0, reserve_share=0.0)
        # 단순 적립식(매달 2 전부 바로 매수): 매달 1단위·예비 0 판을 2배 하면 같다
        full_eq = base_eq * 2
        full_f = [(t, 2 * a) for t, a in base_f]
        half_eq, half_r, half_f = weighted_dca(px, us["DFF"], [], 0, reserve_share=1.0)
        def add(name, eq, r, f):
            rows.append({"대상": an, "방식": name, "넣은 돈": sum(a for _, a in f), "최종 자산": eq.iloc[-1],
                         "단순 적립 대비": eq.iloc[-1] / full_eq.iloc[-1] - 1, "IRR(연)": irr(f, eq.iloc[-1], T),
                         "샤프(입금 제외)": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
                         "자산 최대 낙폭": (eq / eq.cummax() - 1).min()})
        add("단순 적립식(매달 2 바로)", full_eq, base_r, full_f)
        add("1만 적립·1은 현금 보관", half_eq, half_r, half_f)
        curves[(an, "단순")] = full_eq
        for sn, sd in signals.items():
            sd = dedupe(sd[sd >= idx[0]], idx, 20)
            ent = [idx[i] for i in (idx.searchsorted(d, side="right") for d in sd) if i < len(idx)]
            for ex, lab in ((1.0, "2배"), (2.0, "3배")):
                eq, r, f = weighted_dca(px, us["DFF"], ent, ex, reserve_share=1.0)
                add(f"가중({sn}, {lab})", eq, r, f)
                if sn == "둘 중 하나" and lab == "3배":
                    curves[(an, "가중")] = eq
            lines.append(f"[A {an}] {sn}: 신호 {len(ent)}번(20일 중복 제거)")
    T_ = pd.DataFrame(rows)
    T_.to_csv(RES / "15A_weighted_dca.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in T_.iterrows():
        lines.append(f"[A {r['대상']}] {r['방식']}: 최종 {r['최종 자산']:.1f}(넣은 {r['넣은 돈']:.0f}), 단순 대비 {r['단순 적립 대비']:+.1%}, "
                     f"IRR {r['IRR(연)']:.2%}, 샤프 {r['샤프(입금 제외)']:.2f}, 낙폭 {r['자산 최대 낙폭']:.1%}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for j, an in enumerate(assets):
        ax[j].plot(curves[(an, "단순")], color="gray", lw=1, label="단순 적립식(매달 2)")
        ax[j].plot(curves[(an, "가중")], color="#c0504d", lw=1, label="가중 적립(1+예비, 신호 때 2단위 추가)")
        ax[j].set_title(f"{an}: 적립식 가중 매수")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "15A_weighted_dca.png", dpi=130)
    plt.close(fig)
    return T_


# ------------------------------------------------------------------ B
def switch_signal(px, fg, ratio, L_hi, confirm="역전 해소", hold=252, stop=None):
    idx = px.index
    ma20 = px.rolling(20, min_periods=18).mean()
    first = set(C.first_reach(fg, 10, 25))
    lev = pd.Series(1.0, idx)
    armed, on, k_on, e_px = False, False, 0, np.nan
    rprev = ratio.shift(1)
    for k, d in enumerate(idx):
        if d in first:
            armed = True
            if confirm == "즉시":
                on, k_on, armed = True, k, False
                e_px = px.loc[d]
        if armed and not on:
            ok = False
            if confirm in ("역전 해소", "둘 중 하나"):
                ok |= bool(rprev.loc[d] > 1 and ratio.loc[d] < 1)
            if confirm in ("20일선 돌파", "둘 중 하나"):
                ok |= bool(px.loc[d] > ma20.loc[d] and px.shift(1).loc[d] <= ma20.shift(1).loc[d])
            if ok:
                on, k_on, armed = True, k, False
                e_px = px.loc[d]
        if on and stop is not None and px.loc[d] < e_px * (1 - stop):
            on = False   # 손절: 전환일 종가보다 stop 이상 떨어지면 1배로, 다음 첫 10 도달까지 다시 안 켬
        if on and (k - k_on >= hold or (fg.loc[d] > 75 if d in fg.index and pd.notna(fg.loc[d]) else False)):
            on = False
        lev.iloc[k] = L_hi if on else 1.0
    return lev


def lev_backtest(r, dff, lev, cost=C.COST):
    L = lev.shift(1).fillna(1.0)
    cash = dff.shift(1).fillna(0) / 100 / 252
    out = L * r - (L > 1) * (C.FEE3 / 252) - (L - 1).clip(lower=0) * cash
    turn = L.diff().abs().fillna(0)
    return out - turn * cost, L


def part_b(us, fg, ratio, lines):
    rows, eqs = [], {}
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill().loc["2006-06-01":]
        r = px.pct_change().loc[START:]
        dff = us["DFF"].reindex(px.index).ffill()
        fgx = fg.reindex(px.index)
        rat = ratio.reindex(px.index)
        bh = r.copy()
        bh.iloc[0] -= C.COST
        rows.append({"지수": name, "전략": "1배 보유", **C.metrics(bh, r, us["DFF"])})
        eqs[(name, "1배 보유")] = (1 + bh).cumprod()
        r3 = lev_ret(r, dff.loc[START:], 3)
        rows.append({"지수": name, "전략": "3배 보유", **C.metrics(r3, r, us["DFF"])})
        eqs[(name, "3배 보유")] = (1 + r3).cumprod()
        for L in (2, 3):
            for cf in ("즉시", "역전 해소", "20일선 돌파", "둘 중 하나"):
                lv = switch_signal(px, fgx, rat, L, cf).loc[START:]
                sr, Lp = lev_backtest(r, dff.loc[START:], lv)
                m = C.metrics(sr, r, us["DFF"])
                m["고배수 날 비중"] = float((Lp > 1).mean())
                m["전환 횟수"] = int((Lp.diff() > 0).sum())
                rows.append({"지수": name, "전략": f"{L}배 전환({cf})", **m})
                if L == 3 and cf == "역전 해소":
                    eqs[(name, "3배 전환(역전 해소)")] = (1 + sr).cumprod()
                # 보완: 전환일 종가 대비 10% 하락하면 1배 복귀(손절)
                lv = switch_signal(px, fgx, rat, L, cf, stop=0.10).loc[START:]
                sr, Lp = lev_backtest(r, dff.loc[START:], lv)
                m = C.metrics(sr, r, us["DFF"])
                m["고배수 날 비중"] = float((Lp > 1).mean())
                m["전환 횟수"] = int((Lp.diff() > 0).sum())
                rows.append({"지수": name, "전략": f"{L}배 전환({cf}, 10% 손절)", **m})
                if L == 3 and cf == "역전 해소":
                    eqs[(name, "3배 전환(역전 해소, 10% 손절)")] = (1 + sr).cumprod()
    M = pd.DataFrame(rows)
    M.to_csv(RES / "15B_lev_switch.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in M.iterrows():
        ex = f", 고배수 {r['고배수 날 비중']:.0%}·전환 {int(r['전환 횟수'])}번" if pd.notna(r.get("고배수 날 비중")) else ""
        lines.append(f"[B {r['지수']}] {r['전략']}: CAGR {r['CAGR']:.1%}, MDD {r['MDD']:.1%}, 샤프 {r['샤프']:.2f}, "
                     f"알파 t {r['알파 t값']:.2f}{ex}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for j, nm in enumerate(("S&P500", "나스닥100")):
        for s, c in (("1배 보유", "gray"), ("3배 보유", "#9aa9b8"), ("3배 전환(역전 해소)", "#c0504d"),
                     ("3배 전환(역전 해소, 10% 손절)", "#1f3b5c")):
            ax[j].plot(eqs[(nm, s)], color=c, lw=0.9, label=s)
        ax[j].set_yscale("log")
        ax[j].set_title(f"{nm}: 공포 10 뒤 확인 신호에 3배 전환")
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "15B_lev_switch.png", dpi=130)
    plt.close(fig)
    return M


# ------------------------------------------------------------------ C
def lead_index(us, fl):
    f = pd.DataFrame(index=us.index)
    f["term"] = -(us["vix"] / us["vix3m"])
    f["credit_chg"] = -(fl["BAA10Y"] - fl["BAA10Y"].shift(20))
    f["putcall"] = -us["PC_TOTAL"].rolling(5, min_periods=4).mean()
    f["strength"] = (us["b_newhi"] - us["b_newlo"]) / us["b_n52"].replace(0, np.nan)
    P = f.apply(pct_rank)
    out = pd.DataFrame(index=us.index)
    out["lead3"] = P[["term", "credit_chg", "strength"]].mean(axis=1, skipna=False)
    out["lead4"] = P.mean(axis=1, skipna=False).where(P["putcall"].notna())
    return out


def troughs(px, thr=0.15):
    """고점 대비 thr 이상 하락한 구간마다 최저 종가일 (회복해 새 고점 갱신하면 구간 종료)"""
    p = px.dropna()
    peak, peak_d, low, low_d, inside, out = p.iloc[0], p.index[0], np.inf, None, False, []
    for d, v in p.items():
        if v >= peak:
            if inside:
                out.append((peak_d, low_d, low / peak - 1))
            peak, peak_d, low, low_d, inside = v, d, np.inf, None, False
            continue
        if v < low:
            low, low_d = v, d
        if v / peak - 1 <= -thr:
            inside = True
    if inside:
        out.append((peak_d, low_d, low / peak - 1))
    return out


def part_c(us, d, fg, lines):
    L = lead_index(us, d["fred_lagged"]).loc[START:]
    ix = pd.DataFrame({"재구성 공포탐욕": fg, "선행 3요소": L["lead3"], "선행 4요소(~2019)": L["lead4"]})
    ix.to_csv(RES / "15C_lead_index.csv", encoding="utf-8-sig", float_format="%.3f")
    spx = us["spx"].ffill().loc[START:]
    idx = spx.index
    rows = []
    for pk, tr, dd in troughs(spx, 0.15):
        it = idx.get_loc(tr)
        w0 = max(0, it - 120)
        row = {"고점": pk.date(), "바닥": tr.date(), "하락폭": dd}
        for c in ix.columns:
            s = ix[c].iloc[w0:it + 1].dropna()
            if len(s) < 20:
                row[c + " 선행일"] = np.nan
                row[c + " 바닥날 값"] = np.nan
                continue
            row[c + " 선행일"] = it - idx.get_loc(s.idxmin())
            row[c + " 바닥날 값"] = ix[c].loc[tr]
        rows.append(row)
    TR = pd.DataFrame(rows)
    TR.to_csv(RES / "15C_trough_lead.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    lines.append(f"[C] S&P500 15% 이상 하락 바닥 {len(TR)}개: " + ", ".join(f"{r['바닥']}({r['하락폭']:.0%})" for _, r in TR.iterrows()))
    for c in ix.columns:
        x = TR[c + " 선행일"].dropna()
        v = TR[c + " 바닥날 값"].dropna()
        lines.append(f"[C] {c}: 지수 최저가 바닥보다 먼저 온 거래일 중간값 {x.median():.0f}일(평균 {x.mean():.0f}, 표본 {len(x)}), "
                     f"바닥날 값 중간값 {v.median():.1f}")
    # 첫 10 도달 이벤트 성과 비교
    px3 = C.lev3(us["spx"].ffill(), us["DFF"])
    base = C.any_day(us["spx"].ffill(), px3)
    ev_rows = []
    for c in ix.columns:
        ev = C.first_reach(ix[c], 10, 25)
        et = C.event_table(ev, us["spx"].ffill(), px3)
        if c.startswith("선행 4"):
            et = et[pd.to_datetime(et["신호일"]) <= "2019-10-04"]
        ev_rows.append({"지수": c, "이벤트 수": len(et), "바닥 비율": et["바닥"].mean(),
                        "6개월 추가하락 중간값": et["추가하락_1배"].median(),
                        "12개월 중간값": et["12개월"].median(), "12개월 상승 비율": (et["12개월"].dropna() > 0).mean()})
    E = pd.DataFrame(ev_rows)
    E.to_csv(RES / "15C_first10_compare.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in E.iterrows():
        lines.append(f"[C] {r['지수']} 첫 10 도달 {r['이벤트 수']}번: 바닥 {r['바닥 비율']:.0%}, 6개월 추가하락 중간값 {r['6개월 추가하락 중간값']:.1%}, "
                     f"12개월 중간값 {r['12개월 중간값']:.1%}(상승 {r['12개월 상승 비율']:.0%}) / 아무 날 12개월 {base['12개월'].median():.1%}")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(ix["재구성 공포탐욕"].rolling(5).mean(), color="gray", lw=0.7, label="재구성 공포탐욕(5일 평균)")
    ax.plot(ix["선행 3요소"].rolling(5).mean(), color="#c0504d", lw=0.7, label="선행 3요소(5일 평균)")
    for _, r in TR.iterrows():
        ax.axvline(pd.Timestamp(r["바닥"]), color="#1f3b5c", lw=0.8, ls="--")
    ax.set_title("재구성 공포탐욕 vs 선행 공포지수 (점선 = S&P500 15% 이상 하락의 바닥)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "15C_lead_index.png", dpi=130)
    plt.close(fig)
    return TR, E


# ------------------------------------------------------------------ D
def part_d(us, d, lines):
    con = data.connect()
    q = data._q(con, "SELECT `날짜` d, `티커` t, `수정종가` a FROM us_price WHERE `티커` IN ('RSP','SPY')")
    con.close()
    q["d"] = pd.to_datetime(q["d"])
    q["a"] = pd.to_numeric(q["a"], errors="coerce")
    e = q.pivot_table(index="d", columns="t", values="a").reindex(us.index).ffill()
    rel = e["RSP"] / e["SPY"]
    weak = rel < rel.rolling(50, min_periods=45).mean()
    cond = conditions(d)
    cond_rsp = cond.copy()
    cond_rsp["시장 폭 하락"] = weak
    cond5 = cond.copy()
    cond5["동일가중 약세"] = weak
    variants = {
        "기존 4개 중 3개(월)": monthly((cond.sum(axis=1) < 3).astype(float)),
        "폭=동일가중 비율, 4개 중 3개(월)": monthly((cond_rsp.sum(axis=1) < 3).astype(float)),
        "5개 중 3개(월)": monthly((cond5.sum(axis=1) < 3).astype(float)),
        "동일가중 비율 단독(월)": monthly((~weak).astype(float)),
    }
    lines.append(f"[D] 동일가중÷시총가중 50일선 아래인 날 {weak.loc[START:].mean():.0%}, 기존 시장 폭 조건과 일치 "
                 f"{(weak == cond['시장 폭 하락']).loc[START:].mean():.0%}")
    rows = []
    for k, name in (("spx", "S&P500"), ("ndx", "나스닥100")):
        px = us[k].ffill()
        for lev, p in (("1배", px), ("3배", C.lev3(px, us["DFF"]))):
            ar = p.pct_change().loc[START:]
            bh = ar.copy()
            bh.iloc[0] -= C.COST
            rows.append({"지수": name, "배수": lev, "전략": "매수 후 보유", **C.metrics(bh, ar, us["DFF"])})
            for vn, s in variants.items():
                s2 = s.reindex(ar.index).ffill().fillna(1)
                r, pos = C.backtest(s2, ar, us["DFF"].reindex(ar.index))
                rows.append({"지수": name, "배수": lev, "전략": vn, **C.metrics(r, ar, us["DFF"], pos)})
    M = pd.DataFrame(rows)
    M.to_csv(RES / "15D_breadth_ew.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    for _, r in M.iterrows():
        lines.append(f"[D {r['지수']} {r['배수']}] {r['전략']}: CAGR {r['CAGR']:.1%}, MDD {r['MDD']:.1%}, 샤프 {r['샤프']:.2f}, "
                     f"알파 t {r['알파 t값']:.2f}")
    return M


def main():
    d = data.load()
    us = d["us"]
    fg = pd.read_csv(RES / "02_fg_index.csv", index_col=0, parse_dates=True)["fg6"].reindex(us.index)
    ratio = us["vix"] / us["vix3m"]
    lines = []
    only = sys.argv[1:] or ["A", "B", "C", "D"]
    if "A" in only:
        part_a(us, fg, ratio, lines)
    if "B" in only:
        part_b(us, fg, ratio, lines)
    if "C" in only:
        part_c(us, d, fg.loc[START:], lines)
    if "D" in only:
        part_d(us, d, lines)
    (RES / "15_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)


if __name__ == "__main__":
    main()
