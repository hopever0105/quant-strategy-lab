# -*- coding: utf-8 -*-
"""결과 CSV → 결과기록용 마크다운 표(화면 출력)"""
import sys
import pandas as pd

fn = sys.argv[1]
d = pd.read_csv(fn)
f = lambda x: "—" if pd.isna(x) else f"{x:+.2%}".replace("-", "−")
g = lambda x, k=1: "—" if pd.isna(x) else f"{x:.{k}%}".replace("-", "−")
h = lambda x, k=2: "—" if pd.isna(x) else f"{x:.{k}f}".replace("-", "−")
print("| 시장 | 설정 | 후보 | 비용 뒤 거래당 | 진입일 단위(NW t) | 무작위 차이(t) | 진입일 하루 신호 vs 무작위 | 자리20 CAGR·MDD·샤프·알파 t·회전율 | 동일가중 CAGR·MDD·샤프·알파 t | 앞 / 뒤(자리20) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in d.to_dict("records"):
    if pd.isna(r.get("자리20CAGR")):
        print(f"| {'한국' if r['시장']=='KR' else '미국'} | {r['설정']} | {int(r['후보']):,} | {f(r.get('비용뒤'))} | {f(r.get('날짜평균'))} | — | — | 거래 단위만 | — | — |")
        continue
    print(f"| {'한국' if r['시장']=='KR' else '미국'} | {r['설정']} | {int(r['후보']):,} | {f(r['비용뒤'])} | {f(r['날짜평균'])}({h(r['날짜NWt'])}) | "
          f"{f(r['무작위차이'])}({h(r['무작위t'])}) | {f(r['진입일신호'])} vs {f(r['진입일무작위'])} | "
          f"{g(r['자리20CAGR'])}·{g(r['자리20MDD'])}·{h(r['자리20샤프'])}·{h(r['자리20알파t'])}·{h(r['자리20회전율'],1)} | "
          f"{g(r['동일가중CAGR'])}·{g(r['동일가중MDD'])}·{h(r['동일가중샤프'])}·{h(r['동일가중알파t'])} | {g(r['자리20앞'])} / {g(r['자리20뒤'])} |")
