# -*- coding: utf-8 -*-
"""⑥ 연도별 표: 최종 설정들의 연도별 수익(비용 뒤) + 같은 유니버스 동일가중 → results/6_연도별_최종.csv, 화면에 마크다운"""
import sys

import pandas as pd

import ig_lib as I

sys.stdout.reconfigure(encoding="utf-8")
C, EC = I.C, I.EC
cols = [("1", "KR base 하위10 제외"), ("2", "KR cnn_lv 하위10 제외"), ("1", "KR lowvol 하위10 제외"), ("4", "KR brain 상위10+버퍼"), ("3", "KR lgbm 상위10+버퍼"),
        ("1", "US base 하위10 제외"), ("2", "US cnn_lv 하위10 제외"), ("1", "US lowvol 하위10 제외")]
out = {}
for name in ["KR", "US"]:
    ew = EC.ew_of(name, pd.Timestamp("2005-01-03"))
    ew = ew[ew.index >= "2005-01-01"]
    out[f"{name} 동일가중"] = EC.yearly(ew)
for f, c in cols:
    y = pd.read_csv(I.OUT / f"{f}_연도별.csv", index_col=0)
    out[c] = y[c]
df = pd.DataFrame(out)
df = df[df.index >= 2005]
order = ["KR 동일가중"] + [c for _, c in cols if c.startswith("KR")] + ["US 동일가중"] + [c for _, c in cols if c.startswith("US")]
df = df[order]
df.to_csv(I.OUT / "6_연도별_최종.csv", encoding="utf-8-sig")
print("| 연도 | " + " | ".join(order) + " |")
print("|---" * (len(order) + 1) + "|")
for y, r in df.iterrows():
    print(f"| {y} | " + " | ".join(f"{v:.1%}".replace("-", "−") for v in r.values) + " |")
for c in order:
    if c.endswith("동일가중"):
        continue
    e = df[c[:2] + " 동일가중"]
    print(f"{c}: 동일가중 이긴 해 {(df[c] > e).sum()} / {df[c].notna().sum()}")
