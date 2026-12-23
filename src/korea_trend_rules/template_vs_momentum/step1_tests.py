"""시험 1~3. 인자 KR|US"""
from lib import *
nm=sys.argv[1]; mk,ME,X=load(nm); dt=mk["C"].index[ME]; U=X["U"]&np.isfinite(X["fwd"]); T=X["T"]; F=np.where(U,X["fwd"],np.nan); F=np.clip(F,-1,3); out=[]
print(nm,"월 수",len(ME),"유니버스 평균",U.sum(1).mean().round(1),"템플릿 통과 평균",(T&U).sum(1).mean().round(1),"겹침: 12-1 상위 20% 중 통과",round((T&U&(X['mom']>.8)).sum()/(U&(X['mom']>.8)).sum(),3),"고점 상위 20% 중 통과",round((T&U&(X['hi']>.8)).sum()/(U&(X['hi']>.8)).sum(),3),"통과 종목 평균 순위 12-1",round(float(np.nanmean(X['mom'][T&U])),3),"고점",round(float(np.nanmean(X['hi'][T&U])),3),"변동성",round(float(np.nanmean(X['vol'][T&U])),3))
last=len(ME)-1; seg=lambda s:s.loc[s.index<=SPLIT[0]],lambda s:s.loc[s.index>=SPLIT[1]]
def tt(s,lab,**k):
    s=pd.Series(s,index=dt).iloc[:last].dropna(); r=dict(시장=nm,시험=lab,**k)
    for g,x in(("전체",s),("학습",s[s.index<=SPLIT[0]]),("검증",s[s.index>=SPLIT[1]])): z=nw(x.values); r[g]=z.params[0]*12; r[g+"t"]=z.tvalues[0]
    out.append(r)
def fm(vs,lab):
    B=np.full((len(ME),len(vs)),np.nan)
    for i in range(last):
        M=np.column_stack([v[i] for v in vs]); k=U[i]&np.isfinite(M).all(1)
        if k.sum()<60: continue
        A=np.column_stack([np.ones(k.sum()),M[k]]); B[i]=np.linalg.lstsq(A,F[i,k],rcond=None)[0][1:]
    return B
t=T.astype(float); ctl=dict(템플릿=t,모멘텀12_1=X["mom"],고점52주=X["hi"],변동성=X["vol"],반전1개월=X["rev"],규모=X["size"])
for lab,ks in {"1a 템플릿만":["템플릿"],"1b +12-1":["템플릿","모멘텀12_1"],"1c +52주 고점":["템플릿","고점52주"],"1d +둘 다":["템플릿","모멘텀12_1","고점52주"],"1e +변동성·반전·규모":list(ctl),"1f 템플릿 빼고 전부":list(ctl)[1:]}.items():
    B=fm([ctl[k] for k in ks],lab); [tt(B[:,j],lab,변수=k) for j,k in enumerate(ks)]
q=lambda x:np.clip(np.ceil(np.nan_to_num(x,nan=0)*5),1,5).astype(int); a,b,v=q(X["mom"]),q(X["hi"]),q(X["vol"])
def match(P,cell,lab):
    s=np.full(len(ME),np.nan); cov=[]
    for i in range(last):
        c=cell[i]; u=U[i]; p=P[i]&u; n=u&~P[i]; m=np.bincount(c[n],F[i,n],minlength=400); k=np.bincount(c[n],minlength=400); g=p&(k[c]>=3); cov.append(g.sum()/max(1,p.sum())); 
        if g.sum()>=5: s[i]=(F[i,g]-m[c[g]]/k[c[g]]).mean()
    tt(s,lab,변수=f"짝 찾은 비율 {np.mean(cov):.2f}")
match(T,np.zeros_like(a),"2a 통과 − 못 통과(통제 없음)"); match(T,a,"2b 12-1 5분위 맞춤"); match(T,b,"2c 고점 5분위 맞춤"); match(T,a*6+b,"2d 12-1×고점 25칸 맞춤"); match(T,(a*6+b)*6+v,"2e 25칸×변동성 맞춤")
for k,x in(("12-1",X["mom"]),("52주 고점",X["hi"])):
    for lab,M in(("전체 유니버스",U),("템플릿 통과 안",U&T),("템플릿 못 통과 안",U&~T)):
        s=np.full(len(ME),np.nan)
        for i in range(last):
            j=np.flatnonzero(M[i]&np.isfinite(x[i])); 
            if len(j)>=20: o=j[np.argsort(x[i,j])]; h=max(3,len(o)//5); s[i]=F[i,o[-h:]].mean()-F[i,o[:h]].mean()
        tt(s,f"2f {k} 상위−하위 20%",변수=lab)
mean=lambda M:np.array([F[i,M[i]&U[i]].mean() if (M[i]&U[i]).sum()>=5 else np.nan for i in range(len(ME))]); E_=mean(U)
for j,c in enumerate(COND): tt(mean(X["cond"][j])-E_,"3a 조건 하나만 − 전체",변수=c)
for j,c in enumerate(COND): tt(mean(np.delete(X["cond"],j,0).all(0))-E_,"3b 하나 뺀 템플릿 − 전체",변수=c)
tt(mean(T)-E_,"3b 하나 뺀 템플릿 − 전체",변수="(뺀 것 없음)")
n=X["cond"].sum(0); [tt(mean(n==k)-E_,"3c 충족 개수별 − 전체",변수=str(k)) for k in range(8)]
O=pd.DataFrame(out); O.to_csv(RES/f"1_tests_{nm}.csv",index=False,encoding="utf-8-sig"); print((O.assign(**{k:O[k]*100 for k in("전체","학습","검증")})).drop(columns="시장").round(2).to_string())
