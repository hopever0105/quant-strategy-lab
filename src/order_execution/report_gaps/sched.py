from guard import *; MY=HERE
sys.path.insert(0,str(ST/"exec_rl_twap")); import sim_x as X   # 자료 준비만 빌려 씀(체결 계산은 아래 새로 짬)
E,chk=X.prepare(); print(chk); Z=np.load(ST/"intraday_volume/results/검증_예측.npz"); P0=pd.read_pickle(ST/"intraday_volume/cache/panel_v.pkl"); codes=np.array(P0["codes"]); key=pd.MultiIndex.from_arrays([Z["di"],codes[Z["ci"]]]); m=pd.DatetimeIndex(E["d"])>pd.Timestamp("2025-06-30"); E={k:v[m] for k,v in E.items()}; j=key.get_indexer(pd.MultiIndex.from_arrays([E["di"],E["code"]])); print("검증 종목일",len(j),"예측 없는 것",int((j<0).sum())); ok=j>=0; E={k:v[ok] for k,v in E.items()}; j=j[ok]
V,P,sg,adv=E["V"],E["P"],E["sig"],E["adv"]; day=pd.DatetimeIndex(E["d"]); n=len(j); F={"균등":np.repeat([[1/6]*6+[0.]],n,0),"과거평균":E["prof"],"예측":Z["LGBM_최종"][j],"실제":V/V.sum(1,keepdims=True)}; F={k:v/v.sum(1,keepdims=True) for k,v in F.items()}; print("평균 비중",{k:v.mean(0).round(3).tolist() for k,v in F.items()}); print("예측 음수",int((F["예측"]<0).sum()),"L1 %p",{k:round(np.abs(F[k]-F["실제"]).sum(1).mean()*100,2) for k in F})
def avg(f,part=.05,eta=.5,gam=.25,flat=False):
    q=f*(part*adv)[:,None]; before=np.cumsum(q,1)-q; imp=np.minimum(eta*sg[:,None]*np.sqrt(q/V)+gam*sg[:,None]*before/adv[:,None],.5); p=np.ones_like(P) if flat else P; return (f*p*(1-imp)).sum(1)
def nw(x,L=5): x=np.asarray(x); u=x-x.mean(); k=len(x); s=u@u+2*sum((1-i/(L+1))*(u[i:]@u[:-i]) for i in range(1,L+1)); return x.mean(),x.mean()*k/s**.5
def cmp(a,b,**k):
    A,B,T=(avg(F[c],**k) for c in (a,b,"균등")); d=pd.Series((A-B)/T*1e4).groupby(day).mean(); return d
R=[]; 
def row(t,a,b,**k): d=cmp(a,b,**k); h=len(d)//2; v,t_=nw(d.values); R.append(dict(시험=t,비교=f"{a} − {b}",bp=v,t=t_,이긴날=(d>0).mean()*100,앞반=d.iloc[:h].mean(),뒤반=d.iloc[h:].mean(),날수=len(d))); return d
for a,b in (("과거평균","균등"),("예측","균등"),("실제","균등"),("예측","과거평균"),("실제","과거평균")): D=row("기본",a,b); D.rename("bp").to_csv(MY/f"results/1_날짜별_{a}_{b}.csv",encoding="utf-8-sig")
for a,b in (("과거평균","균등"),("예측","균등"),("실제","균등"),("예측","과거평균"),("실제","과거평균")): row("충격만",a,b,flat=True)
for t,k in (("충격 절반",dict(eta=.25)),("충격 2배",dict(eta=1.)),("주문 1%",dict(part=.01)),("주문 10%",dict(part=.1))): row(t,"예측","과거평균",**k); row(t,"실제","과거평균",**k)
R=pd.DataFrame(R); R.to_csv(MY/"results/1_일정비교.csv",index=False,encoding="utf-8-sig"); print(R.round(3).to_string()); b=R.set_index(["시험","비교"]).bp; print("메운 비율: 기본",round(b["기본","예측 − 과거평균"]/b["기본","실제 − 과거평균"],3),"충격만",round(b["충격만","예측 − 과거평균"]/b["충격만","실제 − 과거평균"],3)); d=cmp("예측","과거평균"); q=d.groupby(d.index.to_period("Q")).mean(); print(q.round(2).to_dict())
