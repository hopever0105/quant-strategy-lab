# -*- coding: utf-8 -*-
"""결과기록용 표: python fmt_table.py <접두사> [설정 거르기 문자열(쉼표, 포함)] → results/<접두사>_전략.csv 를 마크다운 표로"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(f"results/{sys.argv[1]}_전략.csv")
if len(sys.argv) > 2 and sys.argv[2]:
    keys = sys.argv[2].split(",")
    d = d[d["설정"].apply(lambda s: any(k in s for k in keys))]
if "비용배수" in d:
    d = d[d["비용배수"] == 1.0] if len(sys.argv) <= 3 else d


def pc(x, s=False):
    return (f"{x:+.1%}" if s else f"{x:.1%}").replace("-", "−")


print("| 시장 | 설정 | CAGR | 샤프 | MDD | 동일가중 대비 알파(t) | 롱숏 월 비용 전(t) | 롱숏 연 비용 뒤 | IC(t) | 연 회전율 | 앞/뒤 알파 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in d.iterrows():
    print(f"| {'한국' if r['시장'] == 'KR' else '미국'} | {r['설정']} | {pc(r['연수익(CAGR)'])} | {r['샤프']:.2f} | {pc(r['최대낙폭'])} | "
          f"{pc(r['동일가중 대비 알파'], True)} ({r['동일가중 대비 t']:.2f}) | {pc(r['롱숏 월(비용 전)'], True)} ({r['롱숏 t']:.2f}) | "
          f"{pc(r['롱숏 연 비용 뒤'], True)} | {r['주 IC']:.3f} ({r['주 IC t']:.1f}) | {r['연 회전율(편도)']:.1f} | "
          f"{pc(r['앞 동일가중 대비 알파'], True)}/{pc(r['뒤 동일가중 대비 알파'], True)} |".replace("−0.0%", "0.0%"))
