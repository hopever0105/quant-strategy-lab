# -*- coding: utf-8 -*-
"""월별 자료 만들기: 미국 팩터(Fama-French)·금리, 한국 국고채, 한국 가치·모멘텀 월별 포트폴리오. KRX 요청 없음."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, pymysql
sys.stdout.reconfigure(encoding="utf-8")
H=Path(__file__).resolve().parent; S=H.parent; W=H/"work"; Q=H.parents[2]/"quant"; t0=time.time()
e=dict(l.strip().split("=",1) for l in open(Q/".env",encoding="utf-8") if "=" in l)
c=pymysql.connect(host=e["DB_HOST"],port=int(e.get("DB_PORT",3306)),user=e["DB_USER"],password=e["DB_PASSWORD"],db=e["DB_NAME"],charset="utf8mb4")
ME=pd.offsets.MonthEnd(0)
def fred(k):
    d=pd.read_sql(f"select 날짜,값 from macro_series where 지표ID='{k}'",c); return pd.Series(d["값"].values.astype(float),index=pd.to_datetime(d["날짜"])).sort_index().dropna()
ff={k:fred(k) for k in ["FF3_Mkt-RF","FF3_SMB","FF3_HML","FF3_RF","FF5_RMW","FF5_CMA","MOM_Mom"]}
F=pd.DataFrame(ff); print("FF 일수익 중앙 절대값(단위 확인)",F.abs().median().round(5).to_dict())
unit=100.0 if F["FF3_Mkt-RF"].abs().median()>0.05 else 1.0
F=F/unit; F.to_pickle(W/"us_daily.pkl")
US=(1+F).groupby(F.index+ME).prod(min_count=15)-1
US.columns=["MKT","SMB","HML","RF","RMW","CMA","MOM"]
R=pd.DataFrame({k:fred(k) for k in ["DGS10","DTB3","T10Y3M","T10Y2Y","USREC"]})
rm=R[["DGS10","DTB3","T10Y3M","T10Y2Y"]].groupby(R.index+ME).last()
rm["CURVE"]=rm["T10Y3M"].fillna(rm["DGS10"]-rm["DTB3"]); rm["USREC"]=R["USREC"].dropna().groupby(R["USREC"].dropna().index+ME).last()
US.join(rm,how="outer").to_pickle(W/"us_m.pkl")
def ecos(i):
    for cyc,fmt in (("M","%Y%m"),):
        d=pd.read_sql(f"select TIME,VALUE from ecos_data where STAT_CODE='721Y001' and CYCLE='{cyc}' and ITEM_CODE1='{i}'",c)
        return pd.Series(d.VALUE.values.astype(float),index=pd.to_datetime(d.TIME,format=fmt)+ME).sort_index()
KR=pd.DataFrame({"y3":ecos("5020000"),"y10":ecos("5050000"),"cd":ecos("2010000")}); KR["CURVE"]=KR.y10-KR.y3; KR["CURVE_CD"]=KR.y3-KR.cd
print("국고 월평균 금리차",KR.CURVE.first_valid_index(),KR.CURVE.last_valid_index(),"역전 달",int((KR.CURVE<0).sum()))
etf=pd.read_sql("select Date d,ticker t,`Adj Close` p from us_price where ticker in ('SPY','IWD','MTUM','IWF') ",c) if "Adj Close" in pd.read_sql("select * from us_price limit 1",c).columns else None
if etf is None: print("us_price 열",list(pd.read_sql("select * from us_price limit 1",c).columns))
else:
    x=etf.pivot(index="d",columns="t",values="p").astype(float); x.index=pd.to_datetime(x.index); x.to_pickle(W/"etf_d.pkl"); print("ETF",x.apply(lambda s:s.first_valid_index()).to_dict(),x.index[-1])
# 한국 월별 포트폴리오
M=pd.read_pickle(S/"magic_formula/work/kr_monthly.pkl"); pm,r,me=M["pm"],M["r"],M["me"]
mc=pd.read_pickle(S/"dual_momentum/work/mcap_kr.pkl"); L=pd.read_csv(Q/"cache/larry/listing_info_v4.csv",dtype=str).drop_duplicates("code").set_index("code")
print("한국 월",me[0].date(),me[-1].date(),len(me),"시총 달력 일치",int(me.isin(mc.index).sum()))
fd=Q/"cache/larry/krx_fund"; fl=sorted(fd.glob("*.csv")); print("KRX 재무 파일",len(fl),fl[0].name,fl[-1].name,list(pd.read_csv(fl[-1],dtype={"code":str}).columns))
BP={}
for f in fl:
    d=pd.read_csv(f,dtype={"code":str}).drop_duplicates("code").set_index("code"); BP[pd.Timestamp(f.stem)]=1/pd.to_numeric(d.PBR,errors="coerce").where(lambda s:s>0)
fk=pd.DatetimeIndex(sorted(BP)); print("재무 기준일",[x.strftime("%y%m%d") for x in fk])
hold={"V":{}, "M":{}, "VL":{}, "ML":{}, "U":{}}; cnt=[]
for i,t in enumerate(me[:-1]):
    if t<pd.Timestamp("2000-04-01") or t not in mc.index: continue
    live=(M["last"]>=t-pd.Timedelta(days=5)); m=mc.loc[t].dropna(); codes=[k for k in m.index if k in pm.columns and live.get(k,False) and k.endswith("0")]
    nm=L["name"].reindex(codes).fillna(""); codes=[k for k,n in zip(codes,nm) if "스팩" not in n]
    u=m.loc[codes].nlargest(500).index
    a=fk[fk<=t]; bp=pd.Series(np.nan,index=u)
    if len(a):
        d0=me[me<=a[-1]][-1]; bp=BP[a[-1]].reindex(u)*(pm.loc[d0,u]/pm.loc[t,u])
    mom=pm.iloc[i-1][u]/pm.iloc[i-12][u]-1 if i>=12 else pd.Series(np.nan,index=u)
    ok=lambda s:s.dropna()
    def leg(s,top):
        s=ok(s); n=int(len(s)*.3); 
        return pd.Series(1/n,index=(s.nlargest(n) if top else s.nsmallest(n)).index) if len(s)>=200 else None
    hold["V"][t],hold["VL"][t]=leg(bp,True),leg(bp,False); hold["M"][t],hold["ML"][t]=leg(mom,True),leg(mom,False); hold["U"][t]=pd.Series(1/len(u),index=u); cnt.append((t,len(u),bp.notna().sum(),mom.notna().sum()))
pd.to_pickle({"hold":hold,"r":r,"me":me},W/"kr_hold.pkl")
C=pd.DataFrame(cnt,columns=["t","유니버스","BP있음","MOM있음"]).set_index("t"); C.to_csv(H/"results/0_한국표본수.csv",encoding="utf-8-sig"); print(C.groupby(C.index.year).mean().round(0).astype(int).T.to_string())
ks=pd.read_csv(Q/"cache/kullamaggie/KS11.csv",index_col=0,parse_dates=True)["c"].sort_index(); ks.to_pickle(W/"kospi_d.pkl")
KR["MKT"]=ks.groupby(ks.index+ME).last().pct_change(); rf=pd.read_csv(Q/"cache/larry/FRED_IR3TIB01KRM156N.csv",index_col=0,parse_dates=True).iloc[:,0].astype(float)
KR["RF"]=(rf.groupby(rf.index+ME).last()/1200).reindex(KR.index).ffill().shift(1); KR.to_pickle(W/"kr_m.pkl")
# CLI 발표판 → 판별 시리즈
for a in ("USA","KOR"):
    d=pd.read_csv(H/f"data/cli_vintage_{a}.csv",usecols=["EDITION","TIME_PERIOD","OBS_VALUE"]); P=d.pivot(index="TIME_PERIOD",columns="EDITION",values="OBS_VALUE"); P.index=pd.PeriodIndex(P.index,freq="M"); P.columns=pd.PeriodIndex([str(x) for x in P.columns],freq="M")
    allm=pd.period_range(P.columns[0],P.columns[-1],freq="M"); print(a,"빠진 판",[str(x) for x in allm if x not in P.columns])
    lag=pd.Series({k:(k-P[k].dropna().index[-1]).n for k in P.columns}); print(" 발표 지연(개월) 분포",lag.value_counts().to_dict()); P.sort_index().to_pickle(W/f"vint_{a}.pkl")
l=pd.read_csv(H/"data/cli_latest.csv"); l=l.pivot(index="TIME_PERIOD",columns="REF_AREA",values="OBS_VALUE"); l.index=pd.PeriodIndex(l.index,freq="M"); l.sort_index().to_pickle(W/"cli_latest.pkl")
print("끝",round(time.time()-t0),"초")
