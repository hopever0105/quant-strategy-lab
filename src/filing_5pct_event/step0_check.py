# -*- coding: utf-8 -*-
"""2-18 글렌 웰링 0단계: 공용 코드 기준값 점검(규칙 9) + 데이터 검사 + 사건 구성. 실제 매매 없음. KRX 요청 없음."""
import numpy as np
import pandas as pd

import gw_lib as G

out = G.Out()
G.touch_queue("0단계 기준값 점검")

# ---------------- 한국 시세
mk = G.kr_market()
C, R = mk["C"], mk["R"]
br = mk["breaks"]
out("[한국 시세]", C.index[0].date(), "~", C.index[-1].date(), "종목", C.shape[1], "| 수정주가 단절 보정", len(br), "건 (이전 기록 4,088건)")
D10 = G.kr_deciles(mk)
fac = G.kr_factors(mk, D10)
ew = D10["ew"].dropna()
idx = mk["idx"]
k_y = idx.groupby(idx.index.year).last().pct_change().dropna()
e_y = (1 + ew).groupby(ew.index.year).prod() - 1
yy = pd.concat([e_y.rename("유니버스동일가중"), k_y.rename("코스피")], axis=1).dropna()
yy["차이"] = yy.iloc[:, 0] - yy.iloc[:, 1]
out("[점검] 유니버스(시총 10분위 대상, 거래대금 1억 이상) 월중 보유 동일가중 vs 코스피 연수익")
out(yy.to_string(float_format=lambda v: f"{v:+.1%}"))
out(f"  상관 {yy.iloc[:, 0].corr(yy.iloc[:, 1]):.3f}, 평균 차이 {yy['차이'].mean():+.1%}p")

# 가격제한폭 초과
lim = mk["lim"]
out("[검사] 가격제한폭 초과(보정 뒤 일간수익 기준) 건수:", int(lim.sum()) if hasattr(lim, "sum") and not isinstance(lim, (int, float)) else lim)

# ---------------- 비용 점검: 1,000만 원 거래
ev_t = pd.DataFrame({"code": [C.columns[C.notna().sum().argmax()]], "date": [C.index[1000]]})
ev_t = G.attach_entry(ev_t, C)
p_nc, _, _, _ = G.follow_port(ev_t, C, mk["O"], mk["rf"], hold=20, cost=0.0)
p_c, _, _, _ = G.follow_port(ev_t, C, mk["O"], mk["rf"], hold=20, cost=G.COST_KR)
i = int(ev_t["i"].iloc[0])
d_first = (p_nc.iloc[i] - p_c.iloc[i]) * 1e7
out(f"[점검] 비용: 1,000만 원 × {G.COST_KR:.2%} = {1e7 * G.COST_KR:,.0f}원 / 엔진 진입일 차감 {d_first:,.0f}원")

# ---------------- 미국 SPY 매수 후 보유 엔진 점검
import data as DM  # dual_momentum/data.py
us = DM.load_us()
spy = DM.load_spy()
UA = us["adj"].copy()
UA["SPY"] = spy.reindex(UA.index)
s = UA["SPY"].dropna()
s = s["2015-01-02":]
n = len(s)
rf_us = DM.load_rf_us(UA.index)
ev_s = pd.DataFrame({"code": ["SPY"], "date": [s.index[0]]})
ev_s = G.attach_entry(ev_s, UA[s.index[0]:], lag=0)
p_spy, _, _, _ = G.follow_port(ev_s, UA[s.index[0]:], UA[s.index[0]:], rf_us, hold=n, cost=0.0, entry_open=False)
eng = (1 + p_spy).prod() ** (252 / n) - 1
direct = (s.iloc[-1] / s.iloc[0]) ** (252 / n) - 1
out(f"[점검] SPY 매수 후 보유 {s.index[0].date()}~{s.index[-1].date()} CAGR 직접 {direct:.4%} / 엔진 {eng:.4%}")
out(f"[미국 시세] us_price 보통주 {us['adj'].shape[1]}종목, ±80% 이상 일간수익 0 처리 {us['nbad']}건(생존편향: 현재 살아 있는 종목 위주)")

# ---------------- 사건 구성 요약
ev, d = G.kr_events()
out(f"[DART] 대량보유 보고 목록 전체 {len(G.dart_raw()):,}건 → 상장(유가·코스닥) 종목 {len(d):,}건 → 신규 5% 사건(원본 보고, 2015~) {len(ev):,}건")
out(ev.groupby(["form", "ftype"]).size().unstack(0).fillna(0).astype(int).to_string())
out("자기 회사 이름 보고(최대주주 계열 등):", int(ev["self"].sum()))
ev.to_csv(G.RES / "kr_events_raw.csv", index=False, encoding="utf-8-sig")

ue, sd = G.us_events(set(us["adj"].columns))
out(f"[SEC] 13D/13G 원본 줄 {len(sd):,} → 시세 있는 대상 회사 사건(2015~) {len(ue):,}건")
out(ue.groupby("kind").size().to_string())
ue.to_csv(G.RES / "us_events_raw.csv", index=False, encoding="utf-8-sig")

out.save("step0_check.txt")
G.log("0단계 기준값 점검·사건 구성 끝 (results/step0_check.txt)")
G.touch_queue("0단계 끝")
