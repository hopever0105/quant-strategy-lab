"""미국 대조: 추세 템플릿 + SPY 200일선 + 변동성 상위 20% 제외, 4년 흑자/이익 조건 (us_fs 처음 공시 값, oneil_canslim us_a). 거래대금 상위 1,000. 설정은 한국에서 정한 그대로"""
from lib import *
import pandas as pd
mk=market("US"); C=mk["C"].ffill(); idx,cols=C.index,C.columns; U=(mk["RA"]<=1000).values
A=pd.read_pickle(STRAT/"oneil_canslim/work/us_a.pkl"); print(A.head(2).to_string()); A=A[A.code.isin(cols)].dropna(subset=["ni"]).sort_values("pend")
H,L=mk["H"].ffill(),mk["L"].ffill(); a,b,c=(C.rolling(n,min_periods=n).mean() for n in(50,150,200)); hi,lo=H.rolling(252,min_periods=200).max(),L.rolling(252,min_periods=200).min()
TT=((C>b)&(C>c)&(b>c)&(c>c.shift(22))&(a>b)&(C>=1.3*lo)&(C>=.75*hi)).values; vol=C.pct_change(fill_method=None).rolling(60,min_periods=40).std().where(pd.DataFrame(U,index=idx,columns=cols)).rank(axis=1,pct=True).values
ix=(1+mk["bench"]).cumprod(); G=(ix>ix.rolling(200).mean()).values; ME=[int(idx.get_loc(d)) for d in month_ends(idx,"2012-12-01")]; ci={k:i for i,k in enumerate(cols)}; g={k:(v.pend.values,v.ni.values,v.avail.values) for k,v in A.groupby("code")}
tg={k:{} for k in("거름망 없음","4년 흑자","이익 조건","자료 있는 종목만")}; n=[]
for s in ME:
    d=np.datetime64(idx[s]); P=np.zeros(len(cols),bool); Q_=P.copy(); K_=P.copy()
    for k,(pe,ni,av) in g.items():
        j=np.flatnonzero(av<=d)
        if len(j)<4 or (d-pe[j[-1]])/np.timedelta64(1,"D")>500: continue
        v=ni[j[-4:]]; i=ci[k]; K_[i]=True; P[i]=(v>0).all(); Q_[i]=P[i] and (np.diff(v)>0).all() and (v[-1]/v[0])**(1/3)-1>=.25
    m=U[s]&TT[s]&(vol[s]<=.8)
    for k,f in(("거름망 없음",np.ones(len(cols),bool)),("4년 흑자",P),("이익 조건",Q_),("자료 있는 종목만",K_)): x=(m&f).astype(float); z=x.sum(); tg[k][s]=x/z*min(1,z/10) if z and G[s] else x*0
    n.append(((U[s]&K_).sum(),(U[s]&P).sum(),(U[s]&Q_).sum()))
print("유니버스 1000 중 자료 있음/4년 흑자/이익 조건 월평균",np.mean(n,axis=0).round(0)); PT={k:portw(mk,v) for k,v in tg.items()}; out=[]
for k,p in PT.items():
    x=(monthly(p["r"])-monthly(PT["자료 있는 종목만"]["r"])); z=nw(x.values).tvalues[0] if k!="자료 있는 종목만" else 0; q=stat(mk,p); out.append(dict(설정=k,시작=str(p["r"].index[0].date()),**q,자료있는대비=x.mean()*12,t=z))
O=pd.DataFrame(out); O.to_csv(RES/"4_us.csv",index=False,encoding="utf-8-sig"); print(O.drop(columns=["지수초과","지수초과t"]).round(3).to_string())
