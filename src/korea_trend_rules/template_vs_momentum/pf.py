from lib import *
D={}
def init(ms=("KR","US")):
    for nm in ms:
        mk,ME,X=load(nm); ix=(1+mk["bench"]).cumprod(); X["reg"]={n:(ix>ix.rolling(n).mean()).values[ME] for n in(100,200)}; mk={k:mk[k] for k in("C","rf","bench","cost","name")}; D[nm]=(mk,ME,X)
def pick(X,i,c):
    U=X["U"][i]; T=X["T"][i]; m=T.copy()
    if c.get("drop") is not None: m=U&np.delete(X["cond"][:,i],c["drop"],0).all(0)
    n=int(m.sum()); v=lambda k:np.where(U,np.nan_to_num(X[k][i],nan=-1),-9)
    s=c.get("sel"); top=lambda z,n:np.isin(np.arange(len(U)),np.argsort(-z,kind="stable")[:n])&U
    if s=="mom": m=top(v("mom"),n)
    if s=="hi": m=top(v("hi"),n)
    if s=="both": m=top(v("mom")+v("hi"),n)
    if s=="all3": m=top(v("mom")+v("hi")+T,n)
    if c.get("f_mom"): m&=X["mom"][i]>=c["f_mom"]
    if c.get("f_hi"): m&=X["hi"][i]>=c["f_hi"]
    if c.get("novol"): m&=X["vol"][i]<=.8
    if c.get("nospike"): m&=X["rev"][i]<=.9
    if c.get("smooth"): m&=X["smooth"][i]>=.5
    return m
def run(nm,c,cost=None,fake=None):
    mk,ME,X=D[nm]; tg={}; R=X["reg"].get(c.get("reg",200))
    for i,s in enumerate(ME):
        m=pick(X,i,c) if fake is None else fake[i]; w=(X["iv"][i]*m if c.get("iv") else m.astype(float)); t=w.sum(); n=m.sum()
        tg[s]=w/t*min(1,n/10) if t>0 and (R is None or R[i]) else np.zeros(len(m))
    return portw(mk,tg,cost=cost,step=c.get("step",1))
def ew(nm): mk,ME,X=D[nm]; return portw(mk,{s:X["U"][i]/max(1,X["U"][i].sum()) for i,s in enumerate(ME)})
