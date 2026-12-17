# -*- coding: utf-8 -*-
"""결과기록용 회차별 표(마크다운) → results/회차표_md.txt"""
import json, pandas as pd
from lib import HERE, run, metrics
R = HERE / "results"; p = pd.read_pickle(R / "panel.pkl"); lg = pd.read_csv(R / "회차표.csv")
lines = ["| 방식 | 회차 | 바꾼 것과 이유 | 연수익 | 최대낙폭 | 샤프(전체) | 학습 샤프 | 변동성 | 회전율(연) | 매매 수 | 1회 비용 후 | t |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in lg.iterrows():
    d, g, t = run(p, json.loads(r["설정"])); m = metrics(d, t); mt = metrics(d[:"2021"], t)
    lines.append(f"| {r.방식} | {r.회차} | {r['바꾼 것']} | {m['연수익']:.2%} | {m['최대낙폭']:.2%} | {m['샤프']:.2f} | {mt['샤프']:.2f} | {m['변동성']:.2%} | {m['회전율_연']:.0f} | {m['매매수']} | {m['1회평균_비용후']:.3%} | {m['t_비용후']:.2f} |")
open(R / "회차표_md.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[2:]).replace("{","(").replace("}",")")[:100])
