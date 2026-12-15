# -*- coding: utf-8 -*-
"""v1 모의 장부와 주문표. 증권사에 연결하지 않는다. 주문을 내지 않는다.

장부 폴더(SYSTEM_HOME/모의장부):
  holdings.csv   종목, 주수, 평균단가
  cash.txt       현금(원)
  nav.csv        날짜, 평가금액, 현금, 주식, 종목수
  주문표_YYYYMMDD.csv   종목, 방향, 주수, 기준가(그날 종가), 금액, 이유

흐름: 리밸런싱 날(그 주 마지막 거래일) 종가 기준으로 목표 비중 → 주수(1주 단위 내림) → 지금 장부와의 차이 = 주문표.
--apply 를 주면 '그날 종가에 비용 0.3%로 체결됐다고 치고' 장부만 고친다. 실제 매매는 본인이 따로 판단.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C


class Ledger:
    def __init__(self, folder: Path, capital: float = C.V1["capital"]):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        hp, cp = self.dir / "holdings.csv", self.dir / "cash.txt"
        if hp.exists():
            h = pd.read_csv(hp, dtype={"종목": str})
            self.shares = h.set_index("종목")["주수"].astype(int)
            self.avg = h.set_index("종목")["평균단가"].astype(float)
        else:
            self.shares = pd.Series(dtype=int)
            self.avg = pd.Series(dtype=float)
        self.cash = float(cp.read_text()) if cp.exists() else float(capital)

    def value(self, px: pd.Series) -> float:
        p = px.reindex(self.shares.index)
        return float(self.cash + (self.shares * p).sum())

    def orders(self, dt, target_w: pd.Series, px: pd.Series, reason: dict | None = None) -> pd.DataFrame:
        nav = self.value(px)
        # 목표 주수: 비용 여유로 0.5% 남기고 내림
        tgt_val = target_w * nav * (1 - 0.005)
        p = px.reindex(tgt_val.index)
        tgt_sh = np.floor(tgt_val / p).fillna(0).astype(int)
        self.skipped = list(tgt_sh[(tgt_sh == 0) & (target_w > 0)].index)   # 1주도 못 사는 종목
        names = sorted(set(tgt_sh.index) | set(self.shares.index))
        cur = self.shares.reindex(names).fillna(0).astype(int)
        tgt = tgt_sh.reindex(names).fillna(0).astype(int)
        d = (tgt - cur)
        d = d[d != 0]
        rows = []
        for k, q in d.items():
            price = float(px.get(k, np.nan))
            rows.append({"종목": k, "방향": "매수" if q > 0 else "매도", "주수": int(abs(q)),
                         "기준가": price, "금액": abs(q) * price,
                         "이유": (reason or {}).get(k, "새로 편입" if q > 0 and cur[k] == 0 else
                                                   "제외" if tgt[k] == 0 else "비중 조정")})
        df = pd.DataFrame(rows, columns=["종목", "방향", "주수", "기준가", "금액", "이유"])
        df = df.sort_values(["방향", "금액"], ascending=[False, False])
        df.to_csv(self.dir / f"주문표_{pd.Timestamp(dt):%Y%m%d}.csv", index=False, encoding="utf-8-sig")
        return df

    def apply(self, dt, orders: pd.DataFrame, cost: float = C.COST_ONE_WAY):
        """모의 체결: 기준가에 체결, 비용은 금액 × cost 를 현금에서 뺌."""
        for _, o in orders.iterrows():
            k, q, p = o["종목"], int(o["주수"]), float(o["기준가"])
            if np.isnan(p):
                continue
            if o["방향"] == "매수":
                old = int(self.shares.get(k, 0))
                self.avg[k] = (self.avg.get(k, 0.0) * old + p * q) / (old + q)
                self.shares[k] = old + q
                self.cash -= p * q * (1 + cost)
            else:
                self.shares[k] = int(self.shares.get(k, 0)) - q
                self.cash += p * q * (1 - cost)
        self.shares = self.shares[self.shares > 0]
        self.avg = self.avg.reindex(self.shares.index)
        self.save()

    def mark(self, dt, px: pd.Series):
        p = px.reindex(self.shares.index)
        stock = float((self.shares * p).sum())
        row = pd.DataFrame([{"날짜": pd.Timestamp(dt).date(), "평가금액": self.cash + stock, "현금": self.cash,
                             "주식": stock, "종목수": len(self.shares)}])
        f = self.dir / "nav.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        old = old[old.get("날짜", pd.Series(dtype=str)).astype(str) != str(pd.Timestamp(dt).date())] if len(old) else old
        pd.concat([old, row]).to_csv(f, index=False, encoding="utf-8-sig")

    def save(self):
        pd.DataFrame({"종목": self.shares.index, "주수": self.shares.values,
                      "평균단가": self.avg.reindex(self.shares.index).values}).to_csv(
            self.dir / "holdings.csv", index=False, encoding="utf-8-sig")
        (self.dir / "cash.txt").write_text(f"{self.cash:.0f}")


def latest_order_sheet(ctx, version: str, folder: Path, apply: bool = False, scale: float = 1.0) -> tuple:
    """가장 최근 리밸런싱일 기준 주문표를 만든다. 반환: (날짜, 주문표, 장부 평가금액)"""
    import strategies as ST
    dt = ctx.dates[-1]
    plan = ST.v1(ctx) if version == "v1" else ST.v2_plan(ctx)
    w = plan[dt] * scale        # v2 낙폭 브레이크가 켜져 있으면 scale=0.5
    px = ctx.p.c.loc[dt]
    led = Ledger(folder)
    od = led.orders(dt, w, px)
    if apply:
        led.apply(dt, od)
    led.mark(dt, px)
    return dt, od, led.value(px), led.skipped
