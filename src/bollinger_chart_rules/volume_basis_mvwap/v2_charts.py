# -*- coding: utf-8 -*-
"""v2 보고서용 차트: step3_rev3.py 의 charts() 를 그대로 쓰되 제목·범례에서 내부 코드 이름(P1·P2)을 빼고 v2_ 파일로 저장.
추가: v2_cond_drop.png(보완 1 표의 설정별 거래당 비용 전 수익, 영상 조건을 뺀 설정 비교, 결과기록 ⑪-6).
저장된 결과(results/*.csv·pkl)만 읽고 다시 계산하지 않는다. 원본 그림은 그대로."""
import importlib.util as iu
import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sp = iu.spec_from_file_location("mb_step3", HERE / "step3_rev3.py")
S = iu.module_from_spec(sp)
sp.loader.exec_module(S)
M = S.M

NAMES = {"P1": "기준가 범위", "P2": "거래량 왜곡"}


def nice(s):
    s = str(s)
    for k, v in NAMES.items():
        s = s.replace(k, v)
    return s


src = inspect.getsource(S.charts)
src = src.replace("def charts(mks):", "def charts_v2(mks):")
src = src.replace("label=lab,", "label=nice(lab),")
src = src.replace('"연도별 수익: P2 근처 10%', '"연도별 수익: 거래량 왜곡 근처 10%')
src = src.replace("Y[cols].plot.bar(ax=ax, width=0.8)", "Y[cols].rename(columns=nice).plot.bar(ax=ax, width=0.8)")
src = src.replace('g.set_index("설정")', 'g.assign(설정=g["설정"].map(nice)).set_index("설정")')
src = src.replace('ax.bar(hb["설정"],', 'ax.bar(hb["설정"].map(nice),')
src = src.replace('"한국 P2 거래량 왜곡 근사 방식별', '"한국 거래량 왜곡 매매법: 왜곡 근사 방식별')
for a in ("3_equity_{name}", "3_yearly_final", "3_factor", "3_hourlyB"):
    src = src.replace(f'"{a}.png"', f'"v2_{a[2:]}.png"')
src = src.replace('p("\n차트 저장', '(lambda *_: None)("')
S.__dict__["nice"] = nice
exec(src, S.__dict__)


def cond_drop():
    d = pd.read_csv(M.RES / "1_rev1_main.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True)
    for ax, (mkt, g) in zip(axes, d.groupby("시장", sort=False)):
        g = g.iloc[::-1]
        y = np.arange(len(g))
        col = ["#4f81bd" if s.endswith("기본") else ("#c0504d" if ("없음" in s or "무관" in s) else "#9bbb59") for s in g["설정"]]
        ax.barh(y, g["비용전"] * 100, color=col)
        ax.set_yticks(y)
        ax.set_yticklabels(g["설정"].map(nice), fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{'한국' if mkt == 'KR' else '미국'}: 설정별 거래당 수익(비용 전, %)\n파랑 = 영상 규칙, 빨강 = 조건 하나 뺌, 초록 = 값 바꿈")
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(M.CH / "v2_cond_drop.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    S.YR.append(pd.read_csv(M.RES / "3_yearly.csv", index_col=0))
    mks = {"KR": M.market("KR"), "US": M.market("US")}
    S.charts_v2(mks)
    cond_drop()
    print("차트 저장:", sorted(p.name for p in M.CH.glob("v2_*.png")))
