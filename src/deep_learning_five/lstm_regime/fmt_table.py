# -*- coding: utf-8 -*-
"""결과기록용 표: python fmt_table.py <태그들(쉼표)> → results/<태그>_성과.csv 를 한 표로"""
import sys

import pandas as pd

import rg_lib as G

sys.stdout.reconfigure(encoding="utf-8")
d = pd.concat([pd.read_csv(G.OUT / f"{t}_성과.csv") for t in sys.argv[1].split(",")])


def pc(x, s=False):
    return (f"{x:+.1%}" if s else f"{x:.1%}").replace("-", "−")


print("| 시장 | 설정 | CAGR | 샤프 | MDD | 변동성 | 평균 비중 | 비중 바뀐 횟수 | 보유 대비 연 초과 | AUC |")
print("|---|---|---|---|---|---|---|---|---|---|")
for _, r in d.iterrows():
    auc = "" if pd.isna(r.get("AUC")) else f"{r['AUC']:.3f}"
    print(f"| {'한국' if r['시장'] == 'KR' else '미국'} | {r['설정']} | {pc(r['연수익(CAGR)'])} | {r['샤프']:.2f} | {pc(r['최대낙폭'])} | {pc(r['변동성'])} | {r['평균 비중']:.2f} | {int(r['비중 바뀐 횟수'])} | {pc(r['보유 대비 연 초과'], True)} | {auc} |")
