# 2016년 1~3분기 보고서에 적힌 전년 값 받기. 기존 backfill/job_dart.py 와 같은 주소·간격(0.12초)·하루 한도(16,000). 연속 실패 3번이면 멈춤. 인증키는 출력하지 않음
import _paths, sys, time, json, random, datetime as dt
from pathlib import Path
sys.path.insert(0, str(_paths.QUANT / "backfill"))
import requests, ap_lib as A
from bf_common import env, state_get
from job_dart import API, GAP, DAILY_CAP, corp_map
KEY = env()["DART_API_KEY"]; OUT = _paths.HERE / "work/prev.jsonl"
st = state_get("dart_fs"); used = st.get("used", 0) if st.get("day") == dt.date.today().isoformat() else 0
cm = corp_map(KEY)
T = A.sql("SELECT DISTINCT 종목코드 c, 사업연도 y, 보고서 r, 재무구분 fd FROM dart_fs_raw WHERE 사업연도=2016 AND 보고서 IN ('11013','11012','11014')")
T = [tuple(x) for x in T.sort_values(["r", "c"]).values]
S = A.sql("SELECT DISTINCT 종목코드 c, 사업연도 y, 보고서 r, 재무구분 fd FROM dart_fs_raw WHERE 사업연도=2017 AND 보고서='11013'")
T += [tuple(x) for x in S.sample(300, random_state=1).values]          # 점검용: 전년 값이 DB 의 전년 보고서 값과 같은지
done = set()
if OUT.exists(): done = {tuple(json.loads(l)["k"]) for l in open(OUT, encoding="utf-8")}
IDS = ("dart_OperatingIncomeLoss", "ifrs-full_Revenue", "ifrs_Revenue", "dart_Revenue"); s = requests.Session(); fail = 0; n = 0; t0 = time.time()
with open(OUT, "a", encoding="utf-8") as f:
    for c, y, r, fd in T:
        k = (c, int(y), r, fd)
        if k in done: continue
        if c not in cm: f.write(json.dumps(dict(k=k, s="nocorp", v=[])) + "\n"); continue
        if used >= DAILY_CAP or dt.datetime.now().strftime("%H:%M") >= "07:30": print("한도·시각으로 멈춤", used); break
        time.sleep(GAP); used += 1
        try: j = s.get(f"{API}/fnlttSinglAcntAll.json", timeout=60, params=dict(crtfc_key=KEY, corp_code=cm[c], bsns_year=int(y), reprt_code=r, fs_div=fd)).json()
        except Exception as e: j = {"status": "ERR" + type(e).__name__}
        q = j.get("status")
        if q not in ("000", "013"):
            fail += 1; print(k, "상태", q, flush=True)
            if q == "020" or fail >= 3: print("연속 실패로 멈춤"); break
            continue
        fail = 0; n += 1
        v = [{a: x.get(a) for a in ("sj_div", "account_id", "account_nm", "rcept_no", "thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "frmtrm_q_amount", "frmtrm_add_amount")} for x in j.get("list", []) if x.get("account_id") in IDS and x.get("sj_div") in ("IS", "CIS")]
        f.write(json.dumps(dict(k=k, s=q, v=v), ensure_ascii=False) + "\n")
        if n % 200 == 0: f.flush(); print(n, len(T), f"{time.time()-t0:.0f}초", flush=True)
print("끝", n, "오늘 사용", used)
