# -*- coding: utf-8 -*-
"""실행 진입점.

  python run.py --source synthetic                 # 가짜 데이터로 v0~v2 + 검증 (어디서나)
  python run.py --source laptop                    # 노트북 DB(ohlc_panel.load + stock_db 시가총액)로
  python run.py --source laptop --orders v1        # + 가장 최근 리밸런싱일 모의 주문표(주문 안 나감)
  python run.py --source laptop --orders v1 --apply  # + 모의 장부에 체결된 걸로 반영

결과: SYSTEM_HOME/결과/<날짜>_<source>/ 에 요약.md, csv, 그림. 증권사·주문·GitHub 와 연결 없음.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C       # noqa: E402
import data              # noqa: E402
import report            # noqa: E402
import strategies as ST  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "laptop"], default="synthetic")
    ap.add_argument("--version", default="all", help="v0|v1|v2|all")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--orders", choices=["v1", "v2"], default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:6.1f}s]", *m, flush=True)
    if a.source == "synthetic":
        p = data.make_synthetic(n=500, seed=a.seed)
    else:
        p = data.load_laptop()
    log("데이터", p.check())
    ctx = ST.Context(p)
    log("리밸런싱", len(ctx.dates), "번, 첫날", ctx.dates[0].date())

    want = ["v0", "v1", "v2"] if a.version == "all" else [a.version]
    results = {}
    for v in ["mkt", "ew"] + want:
        results[v] = ST.run(ctx, v)
        log(v, "끝")
    chk = None
    if not a.no_checks:
        import checks
        chk = checks.run_all(ctx, results)
        log("검증 끝")

    extra = ""
    if a.orders:
        import paper
        scale = 1.0
        if a.orders == "v2" and results.get("v2", {}).get("brake_events"):
            last = results["v2"]["brake_events"][-1]
            scale = C.V2["dd_exposure"] if last[1] == "브레이크 켬" else 1.0
        dt, od, val, skipped = paper.latest_order_sheet(ctx, a.orders, C.SYSTEM_HOME / "모의장부", apply=a.apply, scale=scale)
        extra = (f"## 모의 주문표 ({a.orders}, {dt.date()} 종가 기준)\n\n"
                 f"- 매수 {int((od['방향'] == '매수').sum())}건, 매도 {int((od['방향'] == '매도').sum())}건, "
                 f"장부 평가금액 {val:,.0f}원{' (모의 체결 반영)' if a.apply else ' (반영 안 함)'}\n"
                 f"- 목표 {len(od) + len(skipped)}종목 중 1주도 못 사는 종목 {len(skipped)}개(자본 {C.V1['capital']:,.0f}원 기준)\n"
                 f"- 파일: 모의장부/주문표_{dt:%Y%m%d}.csv. 주문은 나가지 않음")
        log("주문표", len(od), "줄")

    out = Path(a.out) if a.out else C.OUT_DIR / f"{pd.Timestamp.now():%Y%m%d_%H%M}_{a.source}"
    f = report.write(out, ctx, results, chk, p.source, extra)
    log("결과", f)
    print(f.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
