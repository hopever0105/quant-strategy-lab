# -*- coding: utf-8 -*-
"""매일 실행용(장 마감 뒤). results/signal_log.csv 에 그 날 신호·장중 수익을 쌓는다. 모의 기록, 실매매 없음.
규칙: 이미 기록된 (날짜, 코드)의 신호·확률·금액은 고치지 않는다(나중에 바뀌면 '변경감지'에 적음). 장중 수익이 비어 있던 행만 채운다.
미국 자료는 DB 가 늦으면 야후로 이음. 코스피 ETF 자료가 DB 에 아직 없으면 그 날은 '자료대기'로 상태.json 에 남김."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
import recorder as r
H = Path(__file__).resolve().parent; R = H / "results"
START = pd.Timestamp("2026-11-19")   # 1-20 백테스트가 끝난 다음 날부터가 실제 기록(그 전은 재현·검증)
LOG = R / "signal_log.csv"
df, info = r.build(use_yahoo=True)
df = df[df.date >= START].copy(); df["기록시각"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
if LOG.exists():
    old = pd.read_csv(LOG, parse_dates=["date", "us_asof"], dtype={"code": str})
    key = ["date", "code"]
    merged = old.merge(df, on=key, how="outer", suffixes=("", "_new"), indicator=True)
    changes = []
    for i, row in merged[merged["_merge"] == "both"].iterrows():
        if bool(row["signal"]) != bool(row["signal_new"]) or abs(row["pct"] - row["pct_new"]) > 1e-9:
            changes.append((str(row["date"].date()), row["code"], row["signal"], row["signal_new"]))
    new_rows = df.merge(old[key], on=key, how="left", indicator=True); new_rows = new_rows[new_rows["_merge"] == "left_only"].drop(columns="_merge")
    out = pd.concat([old, new_rows], ignore_index=True)
    print(f"기존 {len(old)}행 + 새 {len(new_rows)}행, 변경감지 {len(changes)}건 {changes[:5]}")
else:
    out = df; changes = []; print(f"새 파일 {len(out)}행")
out = out.sort_values(["date", "code"]).reset_index(drop=True)
out.to_csv(LOG, index=False, encoding="utf-8-sig")
etf_last = df.date.max()
st = {"실행": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "기록 행수": int(len(out)), "마지막 기록 날짜": str(etf_last.date()),
      "미국 자료 DB 끝": str(info["us_db_end"].date()), "미국 자료 야후 포함 끝": str(info["us_last"].date()), "야후-DB 겹침 최대 차이": float(info["yahoo_overlap_maxdiff"]),
      "변경감지": len(changes)}
(R / "상태.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(st, ensure_ascii=False))
