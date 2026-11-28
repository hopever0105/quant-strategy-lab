# -*- coding: utf-8 -*-
"""1회차 ③ 마법공식: 원래 가격 / 5일 중앙값 / 칼만 으로 시가총액·E/P 를 바꿔 B·C 판 다시 실행 → results/1_마법공식.csv"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import mf_denoise as F
df, rets = F.run_all()
pd.to_pickle((df, rets), F.L.WORK / "mf1.pkl")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.round(3).to_string()); df.to_csv(F.L.OUT / "1_마법공식.csv", index=False, encoding="utf-8-sig")
