# -*- coding: utf-8 -*-
"""OECD CLI: 최신판 + 매월 발표판(개정 이력). 원본 CSV를 data/ 에 저장, 있으면 건너뜀."""
import time, requests
from pathlib import Path
D=Path(__file__).resolve().parent/"data"
B="https://sdmx.oecd.org/public/rest/data/"
def get(name,url):
    f=D/name
    if f.exists(): print("있음",name); return
    r=requests.get(url,timeout=280); print(name,r.status_code,len(r.content),flush=True); r.raise_for_status()
    f.write_bytes(r.content); time.sleep(4)
get("cli_latest.csv",B+"OECD.SDD.STES,DSD_STES@DF_CLI,/USA+KOR.M.LI...AA...H?startPeriod=1955-01&format=csvfile")
for a in ("USA","KOR"):
    get(f"cli_vintage_{a}.csv",B+f"OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,/{a}.M.LI_AA...?startPeriod=1955-01&format=csvfile")
