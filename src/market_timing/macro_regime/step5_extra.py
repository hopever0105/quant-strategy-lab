# -*- coding: utf-8 -*-
"""개정된 CLI를 썼을 때의 착시, ETF로 옮긴 확인. 인자: US / KR / ETF (따로 병렬 실행)"""
from mr_lib import *
import mr_lib as Z, json, pymysql
A=sys.argv[1]; cfg=json.load(open(RES/"final_cfg.json",encoding="utf-8"))["cfg"]; out=[]
if A in("US","KR"):
    d=load(A); a,b,c,z=SPLIT[A]; L=pd.read_pickle(W/"cli_latest.pkl")[{"US":"USA","KR":"KOR"}[A]].dropna(); X=vint(A); real=dict(Z._V)
    fv=run(A,d,fixed=.5,vol=True); fx=run(A,d,fixed=.5)
    for nm in("실시간 발표판","최신 개정판(같은 지연)","최신 개정판(지연 없음)"):
        if nm!="실시간 발표판":
            Y=pd.DataFrame(index=X.index.union(L.index),columns=X.columns,dtype=float)
            for e in X.columns:
                last=X[e].dropna().index[-1] if "같은" in nm else e
                Y[e]=L.reindex(Y.index).where(Y.index<=last)
            Z._V[{"US":"USA","KR":"KOR"}[A]]=Y; real[nm]=Y  # real 에 잡아 두어 캐시 열쇠(id)가 겹치지 않게
        for cn,cf,bm in(("기본",dict(src="cli"),fx),("최종",cfg,fv)):
            o=run(A,d,**cf)
            for g,s in(("학습",(a,b)),("검증",(c,z)),("전체",(a,z))): p=perf(o,s,bm); out.append(dict(시장=A,자료=nm,설정=cn,구간=g,샤프=p["샤프"],초과연=p["초과연"],초과t=p["초과t"]))
else:
    e=dict(l.strip().split("=",1) for l in open(H.parents[2]/"quant/.env",encoding="utf-8") if "=" in l)
    k=pymysql.connect(host=e["DB_HOST"],port=int(e.get("DB_PORT",3306)),user=e["DB_USER"],password=e["DB_PASSWORD"],db=e["DB_NAME"],charset="utf8mb4")
    x=pd.read_sql("select 날짜 d,티커 t,수정종가 p from us_price where 티커 in ('SPY','IWD','MTUM')",k); x=x.pivot(index="d",columns="t",values="p").astype(float); x.index=pd.to_datetime(x.index); print("ETF 시작",x.apply(lambda s:str(s.first_valid_index())[:10]).to_dict(),"끝",x.index[-1].date())
    spy=x.SPY.dropna(); s0=spy.loc["2001":"2026-10"]; r0=s0.pct_change().dropna(); print("SPY 보유 연 직접",round((s0.iloc[-1]/s0.iloc[0])**(252/len(r0))-1,6),"엔진식",round((1+r0).prod()**(252/len(r0))-1,6))
    m=x.groupby(P(x.index)).last().pct_change(); o=pd.read_pickle(W/"final_US.pkl")["최종"]; w=(o.wV>.5).astype(float); rf=load("US").RF
    r=pd.DataFrame({"최종(가치 IWD / 모멘텀 MTUM)":w*m.IWD+(1-w)*m.MTUM-.002*w.diff().abs().fillna(0),"반반":(m.IWD+m.MTUM)/2,"IWD":m.IWD,"MTUM":m.MTUM,"SPY":m.SPY}).loc["2013-05":"2026-09"].dropna()
    for n in r: q=(1+r[n]).cumprod(); y=r[n]-r["반반"]; out.append(dict(시장="US ETF",설정=n,시작=str(r.index[0]),연수익=q.iloc[-1]**(12/len(q))-1,샤프=sh(r[n]-rf.reindex(r.index).fillna(0)),낙폭=(q/q.cummax()-1).min(),초과연=y.mean()*12,초과t=nw(y)[1][0] if n!="반반" else 0))
O=pd.DataFrame(out); O.to_csv(RES/f"5_{A}.csv",index=False,encoding="utf-8-sig"); print(O.round(3).to_string())
