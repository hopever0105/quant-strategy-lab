# -*- coding: utf-8 -*-
"""결과기록용 표: python fmt_table.py <접두사> → 정확도 표 + 전략 표(비용 1배, 비용 2배 알파 붙임)"""
import sys

import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
pf = sys.argv[1]
a = pd.read_csv(V.OUT / f"{pf}_정확도.csv")
print("| 시장 | 예측기 | 다음 21일 변동성 순위 상관 | 앞 2005~2012 | 뒤 2013~ | 고변동 상위 10% 맞힘률 |")
print("|---|---|---|---|---|---|")
for _, r in a.iterrows():
    print(f"| {'한국' if r['시장'] == 'KR' else '미국'} | {r['예측기']} | {r['변동성 순위 상관']:.3f} | {r['앞 2005~2012']:.3f} | {r['뒤 2013~']:.3f} | {r['고변동 상위10% 맞힘률']:.1%} |")
print()
d = pd.read_csv(V.OUT / f"{pf}_전략.csv")
one = d[(d["비용배수"] == 1.0) & ~d["설정"].str.startswith("동일가중")]
two = d[d["비용배수"] == 2.0].set_index(["시장", "설정"])


def pc(x, s=False):
    return (f"{x:+.1%}" if s else f"{x:.1%}").replace("-", "−")


def tt(x):
    return f"{x:.2f}".replace("-", "−")


print("| 시장 | 설정 | CAGR | MDD | 샤프 | 포트 변동성 | 연 회전율 | 동일가중 대비 알파(t) | 앞/뒤 t | 비용 2배 알파(t) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for _, r in one.iterrows():
    q = two.loc[(r["시장"], r["설정"])] if (r["시장"], r["설정"]) in two.index else None
    c2 = f"{pc(q['동일가중 대비 알파'], True)}({tt(q['동일가중 대비 t'])})" if q is not None else ""
    print(f"| {'한국' if r['시장'] == 'KR' else '미국'} | {r['설정']} | {pc(r['연수익(CAGR)'])} | {pc(r['최대낙폭'])} | {r['샤프']:.2f} | {pc(r['포트 변동성'])} | {r['연 회전율(편도)']:.1f} | "
          f"{pc(r['동일가중 대비 알파'], True)}({tt(r['동일가중 대비 t'])}) | {tt(r['앞 동일가중 대비 t'])} / {tt(r['뒤 동일가중 대비 t'])} | {c2} |")
ew = d[d["설정"].str.startswith("동일가중")]
for _, r in ew.iterrows():
    print(f"\n(동일가중 기준 {'한국' if r['시장'] == 'KR' else '미국'}: CAGR {pc(r['연수익(CAGR)'])}, MDD {pc(r['최대낙폭'])}, 변동성 {pc(r['포트 변동성'])} — 샤프는 무위험 0 으로 계산해 표의 샤프와 직접 비교하지 않음)")
