# -*- coding: utf-8 -*-
"""결과 CSV → 결과기록용 마크다운 표 (사용: python mk_table.py results/1_rev1_main.csv > results/1_rev1_table.md)"""
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
pc = lambda x: "—" if pd.isna(x) else f"{x * 100:+.2f}%"
pc1 = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
tt = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
mk = {"KR": "한국", "US": "미국"}
print("| 시장 | 설정 | 후보 | 보유·승률 | 비용 전(t) | 비용 뒤 거래당 | 진입일 단위(NW t) | 무작위 차이(t) | 자리20 CAGR·MDD·샤프·알파 t·회전율 | 동일가중 CAGR·MDD·샤프·알파 t | 앞 / 뒤(자리20) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in d.iterrows():
    if pd.isna(r.get("자리20CAGR")):
        print(f"| {mk.get(r['시장'], r['시장'])} | {r['설정']} | {int(r['후보']):,} | {r.get('보유', float('nan')):.1f}일 | — | {pc(r.get('비용뒤'))} | {pc(r.get('날짜평균'))}(t {tt(r.get('날짜t'))}) | — | — | — | — |")
        continue
    print(f"| {mk.get(r['시장'], r['시장'])} | {r['설정']} | {int(r['후보']):,} | {r['보유']:.1f}일·{r['승률'] * 100:.0f}% | {pc(r['비용전'])}({tt(r['비용전t'])}) | {pc(r['비용뒤'])} | "
          f"{pc(r['날짜평균'])}({tt(r['날짜NWt'])}) | {pc(r['무작위차이'])}({tt(r['무작위t'])}) | "
          f"{pc1(r['자리20CAGR'])}·{pc1(r['자리20MDD'])}·{r['자리20샤프']:.2f}·{tt(r['자리20알파t'])}·{r['자리20회전율']:.1f} | "
          f"{pc1(r['동일가중CAGR'])}·{pc1(r['동일가중MDD'])}·{r['동일가중샤프']:.2f}·{tt(r['동일가중알파t'])} | {pc1(r['자리20앞'])} / {pc1(r['자리20뒤'])} |")
