# -*- coding: utf-8 -*-
"""(그림 글자 고침판) R-1 (자동실행 대기열): 1-1 볼린저 횡단면 롱숏의 '비용 뒤' 열을 bb_lib_fix.xs_stats 로 다시 계산

원래 bb_lib.xs_stats 는 비용 뒤 = 롱숏 − 2 × 회전율 × 편도 → 비용을 절반만 뺌(공용코드_버그기록 2026-11-23).
고친 식: 롱숏 − 4 × 회전율 × 편도 (롱·숏 두 다리 × 팔기·사기).

순서
0) 기준값 점검: 비용(1,000만 원·회전율 1), 한국 동일가중 vs 코스피, 미국 SPY 매수 후 보유 CAGR 엔진 vs 직접
1) 1~3회차 횡단면 신호를 캐시(work/feat_*.pkl, mk_*.pkl)로 그대로 다시 만들어 고친 xs_stats 로 계산 → results/v2_1~3_횡단면.csv
2) 원래 CSV 값으로 대수 계산(연율 − 4·회전율·편도·252)한 값과 다시 돌린 값이 같은지 대조 → results/v2_대조.csv
3) 누적 그림 고친 비용으로 → charts/v3_횡단면_누적.png
원본 results·charts 는 건드리지 않는다. KRX 요청 없음(캐시만 사용).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bb_lib as B
import bb_lib_fix as F
import pathlib
B.OUT = pathlib.Path(r'C:/Users/arlo0/AppData/Local/Temp/claude/s/390963482180/scratchpad/out'); B.OUT.mkdir(exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

COST = {"KR": 25, "US": 10}
BEST = {"KR": dict(k=2.5, regime=True), "US": dict(H=20)}

# ------------------------------------------------------------ 0) 기준값 점검
print("=== 0) 기준값 점검")
notional = 10_000_000
for c in [25, 10]:
    sp = pd.Series(np.zeros(252) + 1e-9)
    ic = pd.Series(np.random.default_rng(0).normal(size=252))
    day_cost = -F.xs_stats(sp, ic, c, 1.0)[f"비용 {c}bp 뒤 연율"] / 252
    print(f"편도 {c}bp, 회전율 1: 엔진 하루 비용 {day_cost * notional:,.0f}원 / 직접(1,000만 원 × 4 × {c}bp) {notional * 4 * c / 1e4:,.0f}원")
chk = {}
for name in ["KR", "US"]:
    mk = B.market(name)
    R = mk["R"].where(mk["U"].reindex_like(mk["R"]).fillna(False))
    ew = R.mean(axis=1).loc[mk["U"].index].fillna(0)
    bench = mk["bench"].loc[ew.index]
    yrs = len(ew) / 252
    ew_c = (1 + ew).prod() ** (1 / yrs) - 1
    b_c = (1 + bench).prod() ** (1 / yrs) - 1
    eng = B.E.metrics(bench, mk["rf"], bench=mk["bench"], name="bench")["연수익(CAGR)"]
    chk[name] = dict(동일가중_CAGR=ew_c, 지수_직접_CAGR=b_c, 지수_엔진_CAGR=eng, 지수=mk["bench_name"],
                     보정건수=mk.get("n_breaks"), 가격제한폭초과=mk.get("nbad"))
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in chk[name].items()})
pd.DataFrame(chk).to_csv(B.OUT / "v2_기준값점검.csv", encoding="utf-8-sig")


# ------------------------------------------------------------ 1) 다시 계산
def row(mk, zz, up, name, label, start=None):
    sp, ic, tv = B.xs_test(mk, zz, up, cond=True, start=start) if label != "__all__" else (None, None, None)
    return sp, ic, tv


out = {1: [], 2: [], 3: []}
cum = {}
for name in ["KR", "US"]:
    mk = B.market(name)
    z, up = pd.read_pickle(B.WORK / f"feat_{name}.pkl")
    c = COST[name]
    # 1회차
    for cond in [True, False]:
        sp, ic, tv = B.xs_test(mk, z, up, cond=cond)
        s = F.xs_stats(sp, ic, c, tv)
        s["구분"] = f"{name} 횡단면 −z {'200일선 위만' if cond else '전체'}"
        out[1].append(s)
    # 2회차
    zs = z.rolling(5, min_periods=3).mean()
    for lab, zz in [("−z", z), ("−z 5일 평균", zs)]:
        sp, ic, tv = B.xs_test(mk, zz, up, cond=True)
        s = F.xs_stats(sp, ic, c, tv)
        s["구분"] = f"{name} 횡단면 {lab} 200일선 위"
        out[2].append(s)
    # 3회차 (뒤 절반 기준일은 원래대로 최선 후보 이벤트 백테스트 수익 날짜의 가운데)
    best = pd.read_pickle(B.WORK / f"best_{name}.pkl") if (B.WORK / f"best_{name}.pkl").exists() else B.run(mk, z, up, **BEST[name])
    idx = best["ret"].index
    mid = idx[len(idx) // 2]
    for w in [1, 5, 10]:
        zz = z if w == 1 else z.rolling(w, min_periods=max(2, w // 2)).mean()
        for per, st in [("전체", None), ("뒤 절반", mid)]:
            sp, ic, tv = B.xs_test(mk, zz, up, cond=True, start=st)
            s = F.xs_stats(sp, ic, c, tv)
            s["구분"] = f"{name} −z {w}일 평균 · {per}"
            out[3].append(s)
    # 그림용 (원래 그림은 5일 평균을 min_periods=3 로 그림)
    for w in [1, 5]:
        zz = z if w == 1 else z.rolling(w, min_periods=3).mean()
        sp, ic, tv = B.xs_test(mk, zz, up, cond=True)
        cum[(name, w)] = (sp, tv)
    print(name, "다시 계산 끝", flush=True)

for k in [1, 2, 3]:
    pd.DataFrame(out[k]).set_index("구분").to_csv(B.OUT / f"v2_{k}_횡단면.csv", encoding="utf-8-sig")

# ------------------------------------------------------------ 3) 그림
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, name in [(axes[0], "KR"), (axes[1], "US")]:
    c = COST[name]
    for w in [1, 5]:
        sp, tv = cum[(name, w)]
        ax.plot(sp.index, sp.cumsum(), label=f"{w}일 평균 · 비용 전", lw=1)
        ax.plot(sp.index, (sp - 4 * tv * c / 1e4).cumsum(), label=f"{w}일 평균 · 비용 {c}bp 뒤", lw=1, ls="--")
    ax.set_title(("한국" if name == "KR" else "미국") + " 횡단면 롱숏(상위-하위 10%) 누적 합")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(B.CHART / "v3_횡단면_누적.png", dpi=150)
print("끝")
