# -*- coding: utf-8 -*-
"""2단계: 공포탐욕지수 재구성 (미국, 0=극단적 공포 ~ 100=극단적 탐욕)

요소(각각 직전 1년=252거래일 안에서 오늘 값의 백분위 0~100, 탐욕 쪽이 큰 값):
 1 모멘텀        : S&P500 ÷ 125일 이동평균 − 1
 2 주가 강도      : (52주 신고가 수 − 52주 신저가 수) ÷ 비교 가능 종목 수
 3 시장 폭(거래대금): 20일 합계 (상승 종목 거래대금 − 하락 종목 거래대금) ÷ 전체 거래대금
 4 풋/콜          : CBOE 전체 풋/콜 비율 5일 평균 (낮을수록 탐욕 → 부호 반대) - 2006-11~2019-10만 있음
 5 변동성         : VIX ÷ 50일 이동평균 − 1 (낮을수록 탐욕 → 부호 반대)
 6 안전자산 수요   : S&P500 20일 수익률 − 장기국채(TLT) 20일 수익률
 7 정크본드 수요   : BAA−10년 국채 금리차(BAA10Y, 하이일드 가산금리 대용, 발표 시차 1일) (낮을수록 탐욕 → 부호 반대)

지수
- 기본(fg6): 풋/콜을 뺀 6요소 평균 → 2007~2026 전 기간 같은 정의
- 비교(fg7): 풋/콜 있는 2007~2019-10만 7요소 평균
- CNN 과거값은 내려받지 못해(2026-11-23 서버 오류) 상관 비교는 생략

"S&P500 하락폭 + VIX로 약 4분의 3 복원" 검증
- fg6 = a + b·(52주 고점 대비 하락폭) + c·VIX 선형회귀 R², 그리고 VIX를 로그로 바꾼 것·백분위로 바꾼 것도 함께
- 같은 재구성 지수 안에서의 설명력이라, CNN 원 지수에 대한 영상 주장과 같은 비교는 아님(보고서에 명시)

모든 값은 그날 종가로 확정 → 신호는 다음 날 진입(3단계 이후).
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
import data  # noqa: E402

RES = HERE / "results"
CH = HERE / "charts"
WIN = 252
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def pct_rank(s, win=WIN, minp=200):
    """직전 win일(오늘 포함) 안에서 오늘 값의 백분위 0~100. 같은 값은 평균 순위."""
    r = s.rolling(win, min_periods=minp).rank(pct=True)
    n = s.rolling(win, min_periods=minp).count()
    # rank(pct) 는 1/n ~ 1 → 0~100 으로 늘림
    return ((r * n - 1) / (n - 1) * 100).clip(0, 100)


def factors(us, fred_lagged):
    f = pd.DataFrame(index=us.index)
    spx = us["spx"].ffill()
    f["momentum"] = spx / spx.rolling(125, min_periods=120).mean() - 1
    f["strength"] = (us["b_newhi"] - us["b_newlo"]) / us["b_n52"].replace(0, np.nan)
    tot = (us["b_upvol"] + us["b_dnvol"]).rolling(20, min_periods=18).sum()
    f["breadth"] = (us["b_upvol"] - us["b_dnvol"]).rolling(20, min_periods=18).sum() / tot
    f["putcall"] = -us["PC_TOTAL"].rolling(5, min_periods=4).mean()
    vix = us["vix"]
    f["volatility"] = -(vix / vix.rolling(50, min_periods=45).mean() - 1)
    f["safe_haven"] = spx.pct_change(20) - us["tlt"].pct_change(20)
    f["junk"] = -fred_lagged["BAA10Y"]
    return f


def build(log=print):
    d = data.load(log=log)
    us = d["us"]
    f = factors(us, d["fred_lagged"])
    P = f.apply(pct_rank)
    six = ["momentum", "strength", "breadth", "volatility", "safe_haven", "junk"]
    out = P.add_prefix("p_")
    out["fg6"] = P[six].mean(axis=1, skipna=False)
    ok7 = P["putcall"].notna()
    out["fg7"] = P[six + ["putcall"]].mean(axis=1, skipna=False).where(ok7)
    out["spx"] = us["spx"]
    out["ndx"] = us["ndx"]
    out["vix"] = us["vix"]
    out["vix3m"] = us["vix3m"]
    out["dd52"] = us["spx"] / us["spx"].rolling(252, min_periods=240).max() - 1
    out = out.loc["2007-01-01":]
    return out, f


def r2(y, X):
    m = pd.concat([y, X], axis=1).dropna()
    yy = m.iloc[:, 0].values
    XX = np.column_stack([np.ones(len(m)), m.iloc[:, 1:].values])
    b, *_ = np.linalg.lstsq(XX, yy, rcond=None)
    res = yy - XX @ b
    return 1 - res.var() / yy.var(), b, len(m)


def main():
    RES.mkdir(exist_ok=True)
    CH.mkdir(exist_ok=True)
    out, f = build()
    out.to_csv(RES / "02_fg_index.csv", encoding="utf-8-sig", float_format="%.4f")

    lines = []
    fg = out["fg6"]
    lines.append(f"fg6 기간 {fg.first_valid_index().date()}~{fg.last_valid_index().date()}, "
                 f"값 있는 날 {int(fg.notna().sum()):,}, 평균 {fg.mean():.1f}, 표준편차 {fg.std():.1f}")
    lines.append(f"fg6 10 미만 날 {int((fg < 10).sum())}, 25 미만 {int((fg < 25).sum())}, 75 초과 {int((fg > 75).sum())}")
    both = out[["fg6", "fg7"]].dropna()
    lines.append(f"fg6 vs fg7(풋/콜 포함, {both.index[0].date()}~{both.index[-1].date()}) 상관 {both.corr().iloc[0, 1]:.3f}, "
                 f"평균 차이 {(both.fg7 - both.fg6).mean():+.1f}")
    # 요소 간 상관
    cor = out[[c for c in out.columns if c.startswith("p_")]].corr().round(2)
    cor.to_csv(RES / "02_factor_corr.csv", encoding="utf-8-sig")

    # 4분의 3 검증
    rows = []
    X1 = out[["dd52", "vix"]]
    X2 = pd.DataFrame({"dd52": out["dd52"], "logvix": np.log(out["vix"])})
    X3 = pd.DataFrame({"p_dd": pct_rank(data.load()["us"]["spx"] / data.load()["us"]["spx"].rolling(252, min_periods=240).max() - 1).reindex(out.index),
                       "p_vix": pct_rank(-data.load()["us"]["vix"]).reindex(out.index)})
    for name, X in (("하락폭+VIX", X1), ("하락폭+log VIX", X2), ("하락폭 백분위+VIX 백분위", X3)):
        for tgt in ("fg6", "fg7"):
            v, b, n = r2(out[tgt], X)
            rows.append({"설명변수": name, "대상": tgt, "R2": round(v, 3), "표본": n})
        # 20일 변화량으로도
        v, b, n = r2(out["fg6"].diff(20), X.diff(20))
        rows.append({"설명변수": name + " (20일 변화)", "대상": "fg6", "R2": round(v, 3), "표본": n})
    rt = pd.DataFrame(rows)
    rt.to_csv(RES / "02_r2_drawdown_vix.csv", index=False, encoding="utf-8-sig")
    for _, r in rt.iterrows():
        lines.append(f"R² {r['설명변수']} → {r['대상']}: {r['R2']:.3f} (n={r['표본']})")

    # 차트
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    ax[0].plot(out.index, out["spx"], color="#1f3b5c", lw=1)
    ax[0].set_yscale("log")
    ax[0].set_title("S&P500 (로그)")
    ax[1].plot(out.index, out["fg6"], color="#c0504d", lw=0.7, label="재구성 공포탐욕(6요소)")
    ax[1].axhline(10, color="gray", ls="--", lw=0.8)
    ax[1].axhline(25, color="gray", ls=":", lw=0.8)
    ax[1].set_ylim(0, 100)
    ax[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "02_fg_index.png", dpi=130)
    plt.close(fig)

    (RES / "02_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    for s in lines:
        print(s)
    print(cor)


if __name__ == "__main__":
    main()
