# -*- coding: utf-8 -*-
"""결과를 결과 폴더에 남긴다: 요약.md, 장부가치.csv, 연도별.csv, 신호감시.csv, 그림 2장."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager                   # noqa: E402
import pandas as pd                                   # noqa: E402

import config as C                                    # noqa: E402
import engine                                         # noqa: E402

NAMES = {"mkt": "시장(시총가중)", "ew": "동일가중", "v0": "v0", "v1": "v1", "v2": "v2"}


def _font() -> bool:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if f in have:
            plt.rcParams["font.family"] = f
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def _pct(x):
    return "" if pd.isna(x) else f"{x:+.1%}" if abs(x) < 10 else f"{x:.1f}"


def write(out: Path, ctx, results: dict, chk: dict | None, source: str, extra: str = "") -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kor = _font()
    lab = (lambda k: NAMES[k]) if kor else (lambda k: {"mkt": "Market(cap-w)", "ew": "Equal-w"}.get(k, k))

    navs = pd.DataFrame({NAMES[k]: r["nav"] for k, r in results.items()})
    navs.to_csv(out / "장부가치.csv", encoding="utf-8-sig")
    yr = pd.DataFrame({NAMES[k]: engine.yearly(r["nav"]) for k, r in results.items()})
    yr.index = yr.index.year
    yr.to_csv(out / "연도별.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for k, r in results.items():
        ax[0].plot(r["nav"].index, r["nav"].values, label=lab(k), lw=1.6 if k.startswith("v") else 1.0)
        dd = r["nav"] / r["nav"].cummax() - 1
        if k.startswith("v") or k == "ew":
            ax[1].plot(dd.index, dd.values, lw=0.9, label=lab(k))
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    ax[0].set_title("누적 (로그)" if kor else "Cumulative (log)")
    ax[1].set_title("고점 대비 낙폭" if kor else "Drawdown")
    fig.tight_layout()
    fig.savefig(out / "누적과낙폭.png", dpi=120)
    plt.close(fig)

    L = [f"# 퀀트 시스템 v0~v2 결과", "", f"- 데이터: {source}",
         f"- 기간: {ctx.dates[0].date()} ~ {ctx.p.c.index[-1].date()}, 리밸런싱 {len(ctx.dates)}번(4주마다)",
         f"- 비용: 편도 {C.COST_ONE_WAY:.1%}, 체결일 장부에서 바로 뺌. 상장폐지 종목 포함(마지막 가격에 현금화)",
         "- 모의 결과이고 주문은 나가지 않음", "", "## 한눈에", "",
         "| | 연수익률 | 변동성 | 샤프 | 최대낙폭 | 연 회전율 |", "|---|---|---|---|---|---|"]
    for k, r in results.items():
        s = engine.stats(r["nav"], r.get("turnover"))
        L.append(f"| {NAMES[k]} | {s['연수익률']:.1%} | {s['변동성']:.1%} | {s['샤프(현금 0)']:.2f} | "
                 f"{s['최대낙폭']:.1%} | {s.get('연 회전율(편도 합)', float('nan')):.1f} |")
    L += ["", "## 연도별", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---" * (len(yr.columns) + 1) + "|"]
    L += [f"| {y} | " + " | ".join(_pct(x) for x in row) + " |" for y, row in yr.iterrows()]
    L.append("")
    if "v2" in results and results["v2"].get("brake_events"):
        L += ["## v2 낙폭 브레이크", ""] + [f"- {d.date()} {what} ({dd:+.1%})" if dd else f"- {d.date()} {what}"
                                       for d, what, dd in results["v2"]["brake_events"]] + [""]
    if chk:
        L += ["## 검증 (v2 감시 항목)", ""]
        for v in ("v0", "v1", "v2"):
            if v not in chk:
                continue
            o = chk[v]
            L.append(f"### {v}")
            L.append(f"- 동일가중 대비 초과수익 t값(뉴이-웨스트): {o['초과수익 t값(NW)']:.2f}")
            if "무작위 대조" in o:
                rc = o["무작위 대조"]
                L.append(f"- 무작위 대조 {C.V2['n_random']}개보다 나은 비율: {rc['무작위보다 나은 비율']:.0%}")
            b = o["3년 블록"]
            if len(b):
                L.append(f"- 3년 블록에서 동일가중 이김: {int(b['이김'].sum())}/{len(b)}")
            L.append(f"- 상위 5종목이 수익 기여에서 차지한 비중: {o['상위 5종목 기여 비중']:.0%}")
            e = o["2025 뺀 결과"]
            L.append(f"- 2025년 빼면: 전략 {e['전략 연수익률']:.1%}, 동일가중 {e['동일가중 연수익률']:.1%}")
            c2 = o["비용 2배"]
            L.append(f"- 비용 2배: 연 {c2['연수익률']:.1%}, 최대낙폭 {c2['최대낙폭']:.1%}")
            L.append("")
        sm = chk["신호 감시"].copy()
        sm.to_csv(out / "신호감시.csv", index=False, encoding="utf-8-sig")
        chk["신호 기간 차이"].to_csv(out / "신호_기간별_차이.csv", encoding="utf-8-sig")
        L += ["### 신호 감시 (좋은 쪽 − 나쁜 20%, 연환산)", "",
              "| 신호 | 전체 | t값 | BH 통과 | 최근 3년 | 경고 |", "|---|---|---|---|---|---|"]
        for _, r in sm.iterrows():
            L.append(f"| {r['신호']} | {r['기간 평균 차이(연환산)']:+.1%} | {r['t값']:.2f} | "
                     f"{'예' if r['BH 10% 통과'] else '아니오'} | {r[sm.columns[4]]:+.1%} | {r['경고']} |")
        L.append("")
    if extra:
        L += [extra, ""]
    f = out / "요약.md"
    f.write_text("\n".join(L), encoding="utf-8")
    return f
