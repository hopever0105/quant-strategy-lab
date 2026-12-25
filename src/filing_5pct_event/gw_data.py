# -*- coding: utf-8 -*-
"""글렌 웰링 데이터 수집. 실제 매매 없음. KRX 요청 없음.

(가) 한국: OpenDART 공시검색(list.json) 지분공시 중 '주식등의대량보유상황보고서'(pblntf_detail_ty=D001)
    2014-01 ~ 오늘, 3개월 창(회사 지정 없이 검색할 때 DART 제한)마다 100건씩 전 쪽.
    쪽마다 quant/cache/filing_5pct_event/dart/ 에 JSON 으로 저장 → 끊겨도 이어받기. 호출 상한 CAP(이번 실행).
    ※ 같은 키로 08:00 재무 수집이 하루 16,000회를 쓰므로, 이 수집은 1,500회 이하로 묶어 공식 한도 20,000회 아래를 지킨다.
(나) 미국: SEC EDGAR 분기 전체 색인(full-index/<연>/QTR<n>/master.idx) → SC 13D(행동주의 의도) / SC 13G(단순 보유) 원본 신고.
    SEC 공정 사용 규칙: 일반 User-Agent, 초당 10회 미만.
실행: python gw_data.py dart | sec
"""
import os
import gzip
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

import requests

sys.stdout.reconfigure(encoding="utf-8")
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(QUANT / "backfill"))
from bf_common import env  # noqa: E402

CACHE = QUANT / "cache" / "filing_5pct_event"
DC = CACHE / "dart"
SC = CACHE / "sec"
for _d in (DC, SC):
    _d.mkdir(parents=True, exist_ok=True)
LOG = QUANT / "logs" / "filing_5pct_event_data.log"
CAP = 1500
GAP = 0.15
UA = {"User-Agent": "QuantResearch research-bot admin@example.com"}


def log(m):
    s = f"{datetime.now():%Y-%m-%d %H:%M:%S} {m}"
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def windows():
    out = []
    for y in range(2014, date.today().year + 1):
        for a, b in [("0101", "0331"), ("0401", "0630"), ("0701", "0930"), ("1001", "1231")]:
            if f"{y}{a}" > date.today().strftime("%Y%m%d"):
                continue
            out.append((f"{y}{a}", f"{y}{b}"))
    return out


def dart():
    key = env()["DART_API_KEY"]
    sess = requests.Session()
    used = 0
    for bg, ed in windows():
        page, tot = 1, None
        while True:
            fn = DC / f"{bg}_{page:03d}.json"
            last_win = ed >= date.today().strftime("%Y%m%d")
            if fn.exists() and not last_win:
                j = json.loads(fn.read_text(encoding="utf-8"))
            else:
                if used >= CAP:
                    log(f"[dart] 이번 실행 상한 {CAP}회 도달 → 중지(다음 실행이 이어받음)")
                    return
                j = None
                for att in range(4):   # 연결 끊김은 잠시 뒤 다시(호출 수에 포함)
                    time.sleep(GAP if att == 0 else 10 * att)
                    try:
                        used += 1
                        r = sess.get("https://opendart.fss.or.kr/api/list.json", timeout=60,
                                     params=dict(crtfc_key=key, bgn_de=bg, end_de=ed, pblntf_detail_ty="D001",
                                                 page_count=100, page_no=page))
                        j = r.json()
                        break
                    except Exception as ex:  # noqa: BLE001
                        log(f"[dart] {bg} p{page} 연결 오류 {type(ex).__name__} → 재시도 {att + 1}")
                        sess = requests.Session()
                if j is None:
                    log("[dart] 4번 실패 → 중지(다음 실행이 이어받음)")
                    return
                st = j.get("status")
                if st == "013":   # 조회 데이터 없음
                    j = {"status": "013", "list": [], "total_page": 0}
                elif st != "000":
                    log(f"[dart] {bg} p{page} 상태 {st} {j.get('message')} → 중지")
                    return
                fn.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
            tot = j.get("total_page", 0) or 0
            if page >= tot:
                break
            page += 1
        log(f"[dart] {bg}~{ed} {tot}쪽 완료 (이번 실행 호출 {used})")
    log(f"[dart] 전체 완료, 이번 실행 호출 {used}회")


def sec():
    sess = requests.Session()
    for y in range(2014, date.today().year + 1):
        for q in range(1, 5):
            if date(y, 3 * q - 2, 1) > date.today():
                continue
            fn = SC / f"{y}Q{q}.txt.gz"
            cur = (y == date.today().year and (date.today().month - 1) // 3 + 1 == q)
            if fn.exists() and not cur:
                continue
            time.sleep(0.3)
            r = sess.get(f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/master.gz", headers=UA, timeout=180)
            if r.status_code != 200:
                log(f"[sec] {y}Q{q} HTTP {r.status_code}")
                continue
            txt = gzip.decompress(r.content).decode("latin-1")
            keep = [ln for ln in txt.splitlines() if "|SC 13D|" in ln or "|SC 13G|" in ln
                    or "|SCHEDULE 13D|" in ln or "|SCHEDULE 13G|" in ln]
            with gzip.open(fn, "wt", encoding="utf-8") as f:
                f.write("\n".join(keep))
            log(f"[sec] {y}Q{q} 13D/13G 원본 {len(keep)}줄")
    time.sleep(0.3)
    r = sess.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=60)
    (SC / "company_tickers.json").write_bytes(r.content)
    log("[sec] company_tickers.json 저장, 완료")


if __name__ == "__main__":
    {"dart": dart, "sec": sec}[sys.argv[1]]()
