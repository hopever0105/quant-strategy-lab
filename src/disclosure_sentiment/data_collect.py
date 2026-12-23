# -*- coding: utf-8 -*-
"""DART 공시 목록(list.json) 수집 — 유가(Y)·코스닥(K), 공시 유형 B(주요사항)·I(거래소) (A 정기공시는 점수 0이라 12-19 19:12 뺌, 받은 A 파일은 그대로 둠).
4갈래 병렬(분당 약 100회 이하).
주 단위로 cache/list/<유형>_<시장>_<시작일>.parquet 저장(이어받기). KRX 아님.
하루 상한 12,000회(공식 20,000의 60%, 다른 작업 몫 남김), 020(한도) 응답이면 멈춤."""
import json, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cache" / "list"; OUT.mkdir(parents=True, exist_ok=True)
ENV = ROOT.parents[2] / "03_리서치_가치평가" / "valuation" / ".env"
KEY = [l.split("=", 1)[1].strip() for l in open(ENV, encoding="utf-8") if l.startswith("DART_API_KEY=")][0]
CAP = 12000; GAP = 0.15
LOG = ROOT / "cache" / "collect_log.json"


def weeks(start=date(2015, 1, 5), end=date(2026, 12, 18)):
    d = start
    while d <= end:
        yield d, min(d + timedelta(days=6), end)
        d = d + timedelta(days=7)


LOCK = threading.Lock()
STATE = {"used": 0, "stop": None}


def one(task):
    ty, cls, a, b = task
    f = OUT / f"{ty}_{cls}_{a:%Y%m%d}.parquet"
    if f.exists() or STATE["stop"]:
        return
    rows = []; page = 1
    while True:
        with LOCK:
            if STATE["used"] >= CAP:
                STATE["stop"] = "상한"
            if STATE["stop"]:
                return
            STATE["used"] = STATE["used"] + 1
        j = {}
        for t in range(3):
            try:
                j = requests.get("https://opendart.fss.or.kr/api/list.json", params=dict(
                    crtfc_key=KEY, bgn_de=f"{a:%Y%m%d}", end_de=f"{b:%Y%m%d}", corp_cls=cls,
                    pblntf_ty=ty, page_no=page, page_count=100), timeout=30).json()
                break
            except Exception as e:
                time.sleep(5); j = {"status": "ERR", "message": str(e)}
        time.sleep(GAP)
        s = j.get("status")
        if s == "013":
            break
        if s == "020":
            STATE["stop"] = "DART 한도(020)"; return
        if s != "000":
            STATE["stop"] = f"오류 {s} {j.get('message')}"; return
        rows.extend(j["list"])
        if page >= j["total_page"]:
            break
        page = page + 1
    pd.DataFrame(rows, columns=["corp_code", "corp_name", "stock_code", "corp_cls", "report_nm",
                                "rcept_no", "flr_nm", "rcept_dt", "rm"]).to_parquet(f)


def main():
    tasks = [(ty, cls, a, b) for a, b in weeks() for ty in "BI" for cls in "YK"][::-1]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, tasks))
    done = len(list(OUT.glob("[BI]_*.parquet")))
    LOG.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M"), used=STATE["used"], stop=STATE["stop"],
                                   files=done, total=len(tasks)), ensure_ascii=False), encoding="utf-8")
    print("used", STATE["used"], "stop", STATE["stop"], "files", done, "/", len(tasks))


if __name__ == "__main__":
    main()
