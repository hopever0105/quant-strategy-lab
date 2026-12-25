# -*- coding: utf-8 -*-
"""실행 목록 R-2: S&P500 분기 패널 시총 고침(panel_ranked_mcapfix.pkl) + 설비투자 없는 행 FCF 제외로 기존 단계 스크립트 다시 돌리기.

원본 코드·결과는 건드리지 않는다.
 - pd.read_pickle(".../druckenmiller_13f/results/panel_ranked.pkl") 을 가로채 고친 패널(work/panel_fixed_r2.pkl)을 돌려준다.
 - 전략 모듈의 RES·CH·WORK 를 <전략>/results/v2_mcapfix, charts/v2_mcapfix, work/v2_mcapfix 로 바꾼다
   (미국 패널 캐시는 새로 만들고, 한국·시세 캐시는 원래 work 에서 복사해 같은 값을 쓴다).
 - log()·touch_queue() 는 r2_mcapfix/진행기록.md 로만 적는다(옛 실행 목록 파일 안 건드림).
실제 매매 없음. KRX 요청 없음.

실행: python v2_run_mcapfix.py panel                         (고친 패널 만들기·점검 출력)
      python v2_run_mcapfix.py <munger|ackman|cathie> step0_base.py step1_rev1.py ...
"""
import runpy
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
DR = STRAT / "druckenmiller_13f"
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
FIXED = WORK / "panel_fixed_r2.pkl"
_orig_read_pickle = pd.read_pickle


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


def build_fixed():
    """mcapfix 패널 + (그린버그 gb_lib.us_panel(fixed=True) 와 같은 규칙)
    ① 설비투자 계정 없는 행: fcf_yield·fcf_margin 없음 처리 ② 거래대금/시총이 그 분기(같은 src) 중앙의 4배 초과(시총 과소 의심): fcf_yield·ey·bm·ps 없음
    ③ 바뀐 값의 백분위(pr_*)를 (t0, src) 안에서 다시 계산."""
    if FIXED.exists():
        return _orig_read_pickle(FIXED)
    Q = _orig_read_pickle(DR / "results" / "panel_ranked_mcapfix.pkl").copy()
    Q["t0"] = pd.to_datetime(Q["t0"])
    nocap = Q["capex_ttm"].isna()
    Q["r2_nocapex"] = nocap
    for c in ("fcf_yield", "fcf_margin"):
        if c in Q.columns:
            Q.loc[nocap, c] = np.nan
    to = Q["dollar_vol"] / Q["mcap"]
    Q["r2_susp"] = (to / to.groupby([Q["t0"], Q["src"]]).transform("median")) > 4
    for c in ("fcf_yield", "ey", "bm", "ps"):
        Q.loc[Q["r2_susp"], c] = np.nan
    for c in ("mcap", "ps", "ey", "bm", "fcf_yield", "fcf_margin"):
        if c in Q.columns:
            Q["pr_" + c] = Q.groupby(["t0", "src"])[c].rank(pct=True) * 100
    Q.to_pickle(FIXED)
    return Q


def patched_read_pickle(p, *a, **k):
    if Path(str(p)).name == "panel_ranked.pkl":
        return build_fixed()
    return _orig_read_pickle(p, *a, **k)


def check_panel():
    O = _orig_read_pickle(DR / "results" / "panel_ranked.pkl")
    Q = build_fixed()
    O["t0"] = pd.to_datetime(O["t0"])
    so = O[O["src"] == "S&P500"].drop_duplicates(["t0", "yf"]).set_index(["t0", "yf"])
    sq = Q[Q["src"] == "S&P500"].drop_duplicates(["t0", "yf"]).set_index(["t0", "yf"])
    print(f"S&P500 행 {len(sq):,}, 분기 {sq.index.get_level_values(0).nunique()}개")
    print(f"설비투자 계정 없는 행 {sq['r2_nocapex'].mean():.1%}, 시총 과소 의심 행 {sq['r2_susp'].mean():.1%}")
    for c in ("mcap", "fcf_yield", "fcf_margin", "ey", "bm", "ps"):
        a, b = so[c].reindex(sq.index), sq[c]
        ch = ((b - a).abs() > 1e-12 * np.maximum(1, a.abs())) | (a.isna() != b.isna())
        print(f"  {c}: 값 있는 행 옛 {a.notna().mean():.1%} → 새 {b.notna().mean():.1%}, 바뀐 행 {ch.mean():.1%}")
    for c in ("pr_mcap", "pr_fcf_yield", "pr_fcf_margin", "pr_ey"):
        a, b = so[c].reindex(sq.index), sq[c]
        ok = a.notna() & b.notna()
        print(f"  {c}: 둘 다 있는 행 순위상관 {a[ok].corr(b[ok], method='spearman'):.3f}, 10점 넘게 움직인 행 {((a - b).abs() > 10)[ok].mean():.1%}")
    # 점검 표본
    for t, dt in [("AAPL", "2020-09-30"), ("CMCSA", "2026-03-31"), ("EOG", "2020-03-31"), ("MA", "2018-03-31"), ("NVDA", "2024-06-30")]:
        k = (pd.Timestamp(dt), t)
        if k in sq.index:
            print(f"  {t} {dt}: 시총 {so.at[k, 'mcap'] / 1e9:,.0f} → {sq.at[k, 'mcap'] / 1e9:,.0f} 십억 달러, "
                  f"FCF 수익률 {so.at[k, 'fcf_yield']:.1%} → {sq.at[k, 'fcf_yield']:.1%}")


MODS = {"munger": ("munger_quality", "mg_lib"), "ackman": ("ackman_13f", "ack_lib"), "cathie": ("innovation_growth", "cw_lib")}
SKIP_COPY = ("us_panel", "sp_panel", "ret", "_peek", "us_G", "us_books")


def setup(key):
    folder, modname = MODS[key]
    d = STRAT / folder
    sys.path.insert(0, str(d))
    sys.path.insert(0, str(STRAT / "ackman_13f"))
    pd.read_pickle = patched_read_pickle
    import importlib
    M = importlib.import_module(modname)
    A = importlib.import_module("ack_lib")
    old_work = d / "work"
    M.RES, M.CH, M.WORK = d / "results" / "v2_mcapfix", d / "charts" / "v2_mcapfix", old_work / "v2_mcapfix"
    for x in (M.RES, M.CH, M.WORK):
        x.mkdir(parents=True, exist_ok=True)
    for f in old_work.glob("*.pkl"):  # 한국·시세 캐시만 복사(미국 패널·수익률 캐시는 새로)
        if not f.name.startswith(SKIP_COPY) and not (M.WORK / f.name).exists():
            shutil.copy2(f, M.WORK / f.name)
    for nm in ("holdings_stage0.csv", "filings.csv"):  # 13F 입력 파일(패널과 무관)
        if (d / "results" / nm).exists() and not (M.RES / nm).exists():
            shutil.copy2(d / "results" / nm, M.RES / nm)
    if modname == "ack_lib":
        A = M
    else:
        # ack_lib 쪽 sp_panel 캐시도 새로(쓰는 경우 대비)
        A.WORK = STRAT / "ackman_13f" / "work" / "v2_mcapfix"
        A.WORK.mkdir(parents=True, exist_ok=True)
        for f in (STRAT / "ackman_13f" / "work").glob("*.pkl"):
            if not f.name.startswith(SKIP_COPY) and not (A.WORK / f.name).exists():
                shutil.copy2(f, A.WORK / f.name)
    M.log = lambda msg: log(f"[{folder}] {msg}")
    M.touch_queue = lambda stage: None
    return d, M


def main():
    if sys.argv[1] == "panel":
        check_panel()
        return
    key = sys.argv[1]
    d, M = setup(key)
    for st in sys.argv[2:]:
        print(f"\n######## {key} {st} (고친 패널) ########", flush=True)
        sys.argv = [str(d / st)]
        runpy.run_path(str(d / st), run_name="__main__")
        log(f"[{MODS[key][0]}] {st} 고친 패널로 다시 실행 → results/v2_mcapfix/")


if __name__ == "__main__":
    main()
