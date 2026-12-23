"""검증 구간은 여기서 처음 봄. A 본표, B 강건성, C0~C3 무작위 거름망, D 요인·이전 기간 재현, U 미국"""
import sys
a=sys.argv[1]
from pools import *
CF={p:json.load(open(RES/f"cfg_{p}.json",encoding="utf-8")) for p in "TR"}; SG={"T":SEG,"R":{**SEG,"학습":("2005-02-01",SPLIT[0]),"전체":("2005-02-01","2026-12-31")}}; NM={"T":"추세 템플릿","R":"트리"}; out=[]
nof=lambda c:{**{k:v for k,v in c.items() if k!="f"},"cap":1}
def add(P,nm,p,b,ct=None):
    for g,s in SG[P].items():
        o=dict(묶음=NM.get(P,P),설정=nm,구간=g,**stat(mk,p,b,s))
        if ct is not None: x=(monthly(p["r"])-monthly(ct["r"])).loc[s[0]:s[1]].dropna(); z=nw(x.values); o.update(대조초과=x.mean()*12,대조초과t=z.tvalues[0])
        out.append(o)
if a=="A":
    B=ew(); keep={}
    for P in "TR":
        c=CF[P]["cfg"]; f=run(P,c); q=run(P,nof(c)); o=run(P,dict(cap=1)); A=run(P,dict(f="A")); x=run("X",{**c,"reg":True}); keep[P]=dict(fin=f,ctl=q,orig=o,A=A)
        add(P,"최종",f,B,q); add(P,"대조: 최종에서 이익 거름망만 뺌",q,B); add(P,"처음 판(거름망 없음)",o,B); add(P,"이익 조건 거름망",A,B,o); add(P,"원래 판 + 4년 흑자",run(P,dict(f="4년 흑자")),B,o); add(P,"가격 조건 없이 거름망·국면만",x,B)
        for g,s in SG[P].items():
            r=(f["r"]-mk["rf"].reindex(f["r"].index)).loc[s[0]:s[1]]; print(P,"깎은 샤프",g,[round(v,2) for v in deflated_sharpe(r,CF[P]["sr"],CF[P]["trials"])],"대조 대비",[round(v,2) for v in deflated_sharpe((f["r"]-q["r"]).loc[s[0]:s[1]],CF[P]["sr"],CF[P]["trials"])])
        y=lambda r:(1+r).groupby(r.index.year).prod()-1; Y=pd.DataFrame({"최종":y(f["r"]),"거름망 뺌":y(q["r"]),"원래 판":y(o["r"]),"이익 조건":y(A["r"]),"코스피":y(mk["bench"].reindex(f["r"].index))}); Y.to_csv(RES/f"3_yearly_{P}.csv",encoding="utf-8-sig"); print((Y*100).round(1).to_string())
        s=f["r"].sort_values(); print("하위5",{str(k.date()):round(v,3) for k,v in s.head().items()},"상위5",{str(k.date()):round(v,3) for k,v in s.tail()[::-1].items()},"변동성배수",round(f["r"].std()/mk["bench"].reindex(f["r"].index).std(),2))
        z=(monthly(f["r"])-monthly(q["r"])).sort_values(); print("대조 대비 상위 5% 달 빼면 연",round(z.iloc[:-int(len(z)*.05)].mean()*12,4))
    pd.to_pickle(keep,W/"final.pkl")
if a in("BT","BR"):
    P=a[1]; c=CF[P]["cfg"]; B=ew()
    V={"비용 2배":(c,.005)}; 
    for k in FLM: V["거름망 "+k]=({**c,"f":k},None)
    V.update({"변동성 거름 반대로":({**c,"novol":None if c.get("novol") else 1},None),"회전율 상위 20% 제외 추가":({**c,"noturn":1},None),"분기 교체":({**c,"step":3},None),"국면 없음":({**c,"reg":False},None),"손절 8%":({**c,"stop":.08},None),"비중 반대(동일↔역수)":({**c,"iv":None if c.get("iv") else 1},None)})
    for k,(d,co) in V.items(): add(P,k,run(P,d,cost=co),B,run(P,nof(d),cost=co))
if a[0]=="C":
    # 같은 묶음 안에서 거름망 통과 비율만 같은 가짜 거름망(해마다 종목에 무작위 배정)
    P=a[1]; k0=int(a[2:]); c=CF[P]["cfg"]; F=FLM[c["f"]]; R0=[]; ys=np.array([sy(s) for s in ME])
    for sd in range(k0,k0+20):
        rng=np.random.default_rng(sd); G=np.zeros_like(F); 
        for y in np.unique(ys):
            i=np.flatnonzero(ys==y); any_=UM[i].any(0); u=np.flatnonzero(any_); fr=F[i[0]][u].mean(); G[np.ix_(i,u)]=rng.random(len(u))<fr
        p=run(P,c,filt=G); R0.append(dict(seed=sd,**{g:stat(mk,p,None,s)["샤프"] for g,s in SG[P].items()}))
    pd.DataFrame(R0).to_csv(W/f"rand_{P}_{k0}.csv",index=False)
if a=="D":
    B=ew(); r=mk["_R"]; idx_=idx; SH=lambda M,hi,lo:0
    D={}; ch=np.array(ME)
    def ls(M):
        q=np.zeros(len(idx)); o=np.full(len(idx),-1); 
        for i,s in enumerate(ME): o[s+2:]=i
        for t in range(len(idx)):
            if o[t]>=0: m=M[o[t]]; h=m>=.7; l=m<=.3; q[t]=r[t,h].mean()-r[t,l].mean()
        return pd.Series(q,index=idx)
    prof=np.where(UM,np.where(FLM["4년 흑자"],1.,0.),np.nan); prof[np.isnan(prof)]=.5
    D["시장"]=mk["bench"]-mk["rf"]; D["모멘텀"]=ls(np.nan_to_num(X["mom"],nan=.5)); D["저변동"]=-ls(np.nan_to_num(X["vol"],nan=.5)); D["저회전"]=-ls(np.nan_to_num(X["turn"],nan=.5)); Z=monthly(pd.DataFrame(D).fillna(0)); hb=ls(prof); print("4년 흑자 − 아님(동일가중) 연",{g:(round(monthly(hb).loc[s[0]:s[1]].mean()*12,4),round(nw(monthly(hb).loc[s[0]:s[1]].values).tvalues[0],2)) for g,s in SEG.items()})
    for P in "TR":
        c=CF[P]["cfg"]
        for nm,p in(("최종",run(P,c)),("거름망 뺌",run(P,nof(c)))):
            for g,s in SG[P].items(): y=(monthly(p["r"])-monthly(mk["rf"].reindex(p["r"].index))).loc[s[0]:s[1]]; f=nw(y.values,Z.loc[y.index].values); print(NM[P],nm,g,"4요인 알파 연",round(f.params[0]*12,4),"t",round(f.tvalues[0],2),dict(zip(D,f.params[1:].round(2).tolist())))
        for g,s in {"이전 시험 구간 2017-05~":("2017-05-01","2026-12-31"),"새로 본 구간 ~2017-04":("2003-05-01" if P=="T" else "2005-02-01","2017-04-30")}.items():
            for nm,cc in(("원래 판",dict(cap=1)),("이익 조건",dict(f="A")),("이익 조건, 상한 없이 1/n",dict(f="A",cap=1)),("이익 조건 + 손절 8%",dict(f="A",stop=.08)),("4년 흑자",dict(f="4년 흑자"))): q=stat(mk,run(P,cc),B,s); print(NM[P],g,nm,{k:round(q[k],3) for k in("연수익","샤프","낙폭","알파t","종목수")})
if out: O=pd.DataFrame(out); O.to_csv(RES/f"3_{a}.csv",index=False,encoding="utf-8-sig"); print(O[[k for k in["묶음","설정","구간","연수익","샤프","낙폭","회전율","종목수","알파t","구간초과","구간초과t","대조초과","대조초과t","이긴해"] if k in O]].round(3).to_string())
