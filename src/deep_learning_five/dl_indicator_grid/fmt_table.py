# -*- coding: utf-8 -*-
"""결과기록용 표 만들기: python fmt_table.py <결과 접두사>  → results/<접두사>_전략.csv 를 마크다운 표로 출력(비용 1배 행 + 비용 2배 알파)"""
import sys

import pandas as pd

import ig_lib as I

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_csv(I.OUT / f"{sys.argv[1]}_전략.csv")
one = df[df["비용배수"] == 1.0]
two = df[df["비용배수"] == 2.0].set_index(["시장", "설정"]) if (df["비용배수"] == 2.0).any() else None


def pc(x, sign=False):
    s = f"{x:+.1%}" if sign else f"{x:.1%}"
    return s.replace("-", "−")


def tt(x):
    return f"{x:.2f}".replace("-", "−")


print("| 시장 | 설정 | CAGR | MDD | 샤프 | 연 회전율 | 동일가중 대비 알파(t) | 앞/뒤 t | 롱숏 월 비용 전(t) | 주 IC(t) | 비용 2배 알파(t) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in one.iterrows():
    ls = "—" if "제외" in r["설정"] else f"{pc(r['롱숏 월(비용 전)'], True)}({tt(r['롱숏 t'])})"
    c2 = ""
    if two is not None and (r["시장"], r["설정"]) in two.index:
        q = two.loc[(r["시장"], r["설정"])]
        c2 = f"{pc(q['동일가중 대비 알파'], True)}({tt(q['동일가중 대비 t'])})"
    print(f"| {'한국' if r['시장'] == 'KR' else '미국'} | {r['설정']} | {pc(r['연수익(CAGR)'])} | {pc(r['최대낙폭'])} | {r['샤프']:.2f} | {r['연 회전율(편도)']:.1f} | "
          f"{pc(r['동일가중 대비 알파'], True)}({tt(r['동일가중 대비 t'])}) | {tt(r['앞 동일가중 대비 t'])} / {tt(r['뒤 동일가중 대비 t'])} | {ls} | "
          f"{r['주 IC']:.3f}({r['주 IC t']:.1f}) | {c2} |".replace("-0.0%", "0.0%"))
