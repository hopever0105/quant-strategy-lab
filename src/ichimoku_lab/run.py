# -*- coding: utf-8 -*-
"""일목균형표 지수 타이밍 실험 실행 → results/

python run.py
- 11개 지수(현지 통화), 주봉 9·26·52 기본 + 일봉, 파라미터 변경, 비용 2배, 기간 분할
- 같은 입력이면 같은 결과(무작위 이동은 seed 고정)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import data
import ichimoku as ic

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
COST = 0.001
NRAND = 300


def bars_and_returns(d, t, freq):
    x = d["ohlcv"][t]
    b = ic.to_weekly(x) if freq == "W" else x.copy()
    cur, rk = d["index"][t][1], d["index"][t][2]
    per = bt.PER[freq]
    r_idx = b["c"].pct_change()
    rate = d["rate"][rk]
    rate = rate.reindex(rate.index.union(b.index)).ffill().reindex(b.index)
    r_cash = (rate.shift(1) / 100 / per).fillna(0.0)  # 그 봉 시작 시점 금리
    mac = ic.macro_frame(d, b.index, cur, freq)
    return b, r_idx, r_cash, mac, cur, per


def fast_sharpe(w, r_idx, r_cash, cost, per):
    wl = np.r_[0.0, w[:-1]]
    turn = np.abs(np.diff(np.r_[0.0, wl]))
    r = wl * r_idx + (1 - wl) * r_cash - cost * turn
    ex = r - r_cash
    sd = ex.std()
    return ex.mean() / sd * np.sqrt(per) if sd > 0 else np.nan


def rand_pct(pos, r_idx, r_cash, cost, per, n=NRAND, seed=0):
    w, ri, rc = pos.values, r_idx.values, r_cash.values
    real = fast_sharpe(w, ri, rc, cost, per)
    rng = np.random.default_rng(seed)
    m = len(w)
    sh = np.array([fast_sharpe(np.roll(w, rng.integers(per, m - per)), ri, rc, cost, per) for _ in range(n)])
    return float(np.mean(sh < real) * 100)


def one(d, t, freq="W", p=(9, 26, 52), cost=COST, codes=None, do_rand=True, keep=None):
    b, r_idx, r_cash, mac, cur, per = bars_and_returns(d, t, freq)
    strat, I = ic.strategies(b, mac, cur, p)
    # 평가 시작: 구름·기준선이 처음 생긴 다음 봉 (보유도 같은 구간)
    start = I.index[(I["top"].notna() & I["kij"].notna())][0]
    sl = r_idx.index > start
    ri, rc = r_idx[sl].fillna(0.0), r_cash[sl]
    bh = ri.copy()
    rows, rets = [], {}
    mb = bt.metrics(bh, rc, per=per)
    yr_rows = {"보유": mb.pop("_연도별")}
    rows.append({"지수": t, "이름": d["index"][t][0], "주기": freq, "파라미터": "-".join(map(str, p)), "전략": "BH",
                 "전략명": "보유", "분류": "기준", **mb, "투자비중": 1.0, "매매(연)": 0.0})
    rets["BH"] = bh
    for code, (name, pos, grp) in strat.items():
        if codes and code not in codes:
            continue
        pos = pos[sl]
        r, wl, turn = bt.run(pos, ri, rc, cost)
        m = bt.metrics(r, rc, wl, turn, per=per, bench=bh)
        yr_rows[code] = m.pop("_연도별")
        m["무작위 이동 대비 백분위"] = rand_pct(pos.shift(0), ri, rc, cost, per) if do_rand else np.nan
        rows.append({"지수": t, "이름": d["index"][t][0], "주기": freq, "파라미터": "-".join(map(str, p)), "전략": code,
                     "전략명": name, "분류": grp, **m})
        rets[code] = r
    rets["_cash"] = rc
    return rows, rets, yr_rows


def ew(rets_by_index, code):
    """지수별 전략 수익을 같은 비중으로(그 시점에 데이터 있는 지수만)"""
    df = pd.DataFrame({t: v[code] for t, v in rets_by_index.items() if code in v})
    return df.mean(axis=1, skipna=True).dropna()


def summarize(res, rets_by_index, per, cost_label=""):
    res = pd.DataFrame(res)
    bh = res[res["전략"] == "BH"].set_index("지수")
    bh_ew = ew(rets_by_index, "BH")
    rc_ew = pd.DataFrame({t: v["_cash"] for t, v in rets_by_index.items()}).mean(axis=1).reindex(bh_ew.index).fillna(0)
    rows = []
    for code, g in res.groupby("전략", sort=False):
        g = g.set_index("지수")
        dsh = g["샤프"] - bh.loc[g.index, "샤프"]
        dmdd = g["최대낙폭"] - bh.loc[g.index, "최대낙폭"]
        dcagr = g["연수익률"] - bh.loc[g.index, "연수익률"]
        e = ew(rets_by_index, code)
        me = bt.metrics(e, rc_ew, per=per, bench=bh_ew if code != "BH" else None)
        cut = pd.Timestamp("2008-01-01")
        def sh(x, lo, hi):
            x = x[(x.index >= lo) & (x.index < hi)]
            c = rc_ew.reindex(x.index)
            ex = x - c
            return ex.mean() / ex.std() * np.sqrt(per)
        rows.append({"전략": code, "전략명": g["전략명"].iloc[0], "분류": g["분류"].iloc[0], "지수 수": len(g),
                     "샤프 중앙값": g["샤프"].median(), "샤프 차이 중앙값": dsh.median(),
                     "보유보다 샤프 높은 지수": f"{(dsh > 0).sum()}/{len(g)}",
                     "연수익률 차이 중앙값": dcagr.median(), "최대낙폭 개선 중앙값": dmdd.median(),
                     "투자비중 중앙값": g.get("투자비중", pd.Series([1.0])).median(),
                     "매매(연) 중앙값": g.get("매매(연)", pd.Series([0.0])).median(),
                     "무작위 이동 대비 백분위 중앙값": g["무작위 이동 대비 백분위"].median() if "무작위 이동 대비 백분위" in g else np.nan,
                     "동일가중 샤프": me.get("샤프"), "동일가중 연수익률": me.get("연수익률"), "동일가중 최대낙폭": me.get("최대낙폭"),
                     "동일가중 알파t": me.get("알파t(보유 대비)", np.nan),
                     "동일가중 샤프 ~2007": sh(e, pd.Timestamp("1900-01-01"), cut),
                     "동일가중 샤프 2008~": sh(e, cut, pd.Timestamp("2100-01-01"))})
    return pd.DataFrame(rows)


def main():
    d = data.load()
    tickers = list(d["index"])

    # 1) 주봉 기본
    allrows, rets_w, yrs = [], {}, {}
    for t in tickers:
        rows, rets, yr = one(d, t, "W")
        allrows += rows
        rets_w[t] = rets
        yrs[t] = yr
        print(t, "완료", flush=True)
    pd.DataFrame(allrows).to_csv(OUT / "w_by_index.csv", index=False, encoding="utf-8-sig")
    sw = summarize(allrows, rets_w, 52)
    sw.to_csv(OUT / "w_summary.csv", index=False, encoding="utf-8-sig")
    # 연도별(동일가중)
    yr_ew = {}
    for code in ["BH"] + [c for c in rets_w[tickers[0]] if c.startswith("S")]:
        e = ew(rets_w, code)
        yr_ew[code] = (1 + e).groupby(e.index.year).prod() - 1
    pd.DataFrame(yr_ew).to_csv(OUT / "w_yearly_ew.csv", encoding="utf-8-sig")
    pd.to_pickle(rets_w, OUT / "_rets_w.pkl")

    # 2) 비용 2배
    rows2, rets2 = [], {}
    for t in tickers:
        r, rr, _ = one(d, t, "W", cost=COST * 2, do_rand=False)
        rows2 += r
        rets2[t] = rr
    summarize(rows2, rets2, 52).to_csv(OUT / "w_summary_cost2x.csv", index=False, encoding="utf-8-sig")

    # 3) 파라미터 변경 (주요 전략만)
    key = ["S01", "S02", "S03", "S04", "S05", "S07", "S08", "S16", "S19", "S21", "S26", "Z1", "Z2", "Z3"]
    prow = []
    for p in [(7, 22, 44), (12, 33, 66), (18, 52, 104), (5, 13, 26)]:
        rows3, rets3 = [], {}
        for t in tickers:
            r, rr, _ = one(d, t, "W", p=p, codes=key, do_rand=False)
            rows3 += r
            rets3[t] = rr
        s = summarize(rows3, rets3, 52)
        s.insert(0, "파라미터", "-".join(map(str, p)))
        prow.append(s)
    pd.concat(prow).to_csv(OUT / "w_params.csv", index=False, encoding="utf-8-sig")

    # 4) 일봉: 9·26·52일, 주봉과 같은 길이(45·130·260일)
    drow = []
    for p in [(9, 26, 52), (45, 130, 260)]:
        rows4, rets4 = [], {}
        for t in tickers:
            r, rr, _ = one(d, t, "D", p=p, codes=key, do_rand=False)
            rows4 += r
            rets4[t] = rr
        s = summarize(rows4, rets4, 252)
        s.insert(0, "파라미터", "일봉 " + "-".join(map(str, p)))
        drow.append(s)
    pd.concat(drow).to_csv(OUT / "d_summary.csv", index=False, encoding="utf-8-sig")
    print("저장 완료")


if __name__ == "__main__":
    main()
