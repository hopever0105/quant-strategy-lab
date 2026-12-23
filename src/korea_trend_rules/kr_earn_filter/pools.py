from lib import *
mk=market("KR"); C=mk["C"].ffill(); idx,cols=C.index,C.columns; U=(mk["RK"]<=500).values; N_=earn(cols); FL=flags(N_)
ME=[int(idx.get_loc(d)) for d in month_ends(idx,"2003-04-01")]; sy=lambda s:idx[s].year if idx[s].month>=4 else idx[s].year-1
ix=(1+mk["bench"]).cumprod(); REG=(ix>ix.rolling(200).mean()).values
def tmpl():
    H,L=mk["H"].ffill(),mk["L"].ffill(); a,b,c=(C.rolling(n,min_periods=n).mean() for n in(50,150,200)); hi,lo=H.rolling(252,min_periods=200).max(),L.rolling(252,min_periods=200).min()
    return ((C>b)&(C>c)&(b>c)&(c>c.shift(22))&(a>b)&(C>=1.3*lo)&(C>=.75*hi)).values   # 장부 38번 정의(종가>50일선 없음)
fn=W/"feat.pkl"
if fn.exists(): X=pd.read_pickle(fn)
else:
    r=C.pct_change(fill_method=None); vol=r.rolling(60,min_periods=40).std(); uu=pd.DataFrame(U,index=idx,columns=cols); pr=lambda x:x.where(uu).rank(axis=1,pct=True).values[ME]
    mc=pd.read_pickle(STRAT/"dual_momentum/work/mcap_kr.pkl").reindex(columns=cols).reindex(idx,method="ffill",limit=25)
    X=dict(tt=tmpl()[ME],vol=pr(vol),turn=pr(mk["amt"].rolling(20,min_periods=10).mean()/mc),mom=pr(C.shift(21)/C.shift(252)-1),hi=(C/C.rolling(252,min_periods=200).max()).values[ME],iv=(1/vol.clip(lower=.005)).fillna(0).values[ME])
    P=None
    for f in("pred2_KR_reg_mkt","pred3_KR_reg_mkt_s1","pred3_KR_reg_mkt_s2"):
        d=pd.read_pickle(STRAT/f"ml_tree_rank/work/{f}.pkl"); d=d[d.p.notna()].pivot(index="d",columns="code",values="p"); d=d.rank(axis=1,pct=True); P=d if P is None else P.add(d)
    P=P.reindex(columns=cols); Z=np.full((len(ME),len(cols)),np.nan)
    for i,s in enumerate(ME):
        k=P.index[(P.index<=idx[s])&(P.index>idx[s]-pd.Timedelta(days=8))]
        if len(k): Z[i]=P.loc[k[-1]].where(pd.Series(U[s],index=cols)).rank(pct=True).values
    X["tree"]=Z; pd.to_pickle(X,fn)
FLM={k:np.stack([v.loc[sy(s)].values for s in ME]) for k,v in FL.items()}; UM=U[ME]
def targets(pool,c,filt=None):
    """pool T=추세 템플릿, R=트리, X=가격 조건 없음. c: 설정. filt: 거름망 행렬(월×종목) 직접 지정"""
    f=filt if filt is not None else (FLM[c["f"]] if c.get("f") else np.ones_like(UM)); tg={}; prev=np.zeros(len(cols),bool)
    for i,s in enumerate(ME):
        if pool=="R" and np.isnan(X["tree"][i]).all(): 
            if i<21 or idx[s].year<2005: continue
        m=UM[i]&f[i]
        if c.get("novol"): m&=X["vol"][i]<=.8
        if c.get("noturn"): m&=X["turn"][i]<=.8
        if c.get("mom"): m&=X["mom"][i]>=.5
        if c.get("hi"): m&=X["hi"][i]>=.85
        if pool=="T": m&=X["tt"][i]
        if pool=="R":
            p=np.nan_to_num(X["tree"][i],nan=0)
            if c.get("within"): k=np.flatnonzero(m); sel=np.zeros_like(m); sel[k[np.argsort(-p[k])[:max(1,int(round(len(k)*c["within"])))]]]=True; m=sel&(p>0)
            else:
                q=np.flatnonzero(UM[i]&(p>0)); n=int(round(len(q)*.1)); keep=prev&(p>=.7)&UM[i]; k=[j for j in q[np.argsort(-p[q])] if not keep[j]][:max(0,n-keep.sum())]; st=keep.copy(); st[k]=True; prev=st; m=m&st
        w=np.zeros(len(cols)); n=m.sum()
        if n and not (c.get("reg",pool!="R") and not REG[s]):
            x=X["iv"][i]*m if c.get("iv") else m.astype(float); cap=c.get("cap",10); w=x/x.sum()*min(1,n/cap) if x.sum()>0 else w
        tg[s]=w
    return tg
def run(pool,c,cost=None,filt=None): return portw(mk,targets(pool,c,filt),cost=cost,step=c.get("step",1),stop=c.get("stop"))
def ew(): return portw(mk,{s:UM[i]/UM[i].sum() for i,s in enumerate(ME)})
