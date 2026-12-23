# -*- coding: utf-8 -*-
"""S-008 공용: 레짐(실시간 판), 팩터 고르기 매매, 비용, 성과."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
H=Path(__file__).resolve().parent; W=H/"work"; RES=H/"results"; CH=H/"charts"
P=lambda s: pd.PeriodIndex(s,freq="M")
SPLIT={"US":("2001-01","2013-12","2014-01","2026-09"),"KR":("2006-05","2015-12","2016-01","2026-10")}
NAMES={0:"수축",1:"회복",2:"둔화",3:"확장"}

def load(mk):
    if mk=="US":
        d=pd.read_pickle(W/"us_m.pkl"); d.index=P(d.index); d["V"]=d.HML; d["M"]=d.MOM; d["U"]=0.0
        # 팩터 안 정기 교체비용 가정(월): 모멘텀 0.10%, 가치 0.02%
        d["cV"]=.0002; d["cM"]=.0010; d["cU"]=0.; hold=None
        d=d.loc["1961-01":]
    else:
        d=pd.read_pickle(W/"kr_m.pkl"); d.index=P(d.index); f=W/"kr_legs.pkl"
        if not f.exists(): legs().to_pickle(f)
        d=d.join(pd.read_pickle(f)); hold=1; d=d.loc["2002-05":"2026-10"]
    return d

def legs():
    K=pd.read_pickle(W/"kr_hold.pkl"); r,me=K["r"],K["me"]; out={}
    for k,h in K["hold"].items():
        prev=None; ret={}; co={}
        for i,t in enumerate(me[:-1]):
            w=h.get(t)
            if w is None: prev=None; continue
            x=r.iloc[i+1].reindex(w.index).fillna(0.); n=pd.Period(me[i+1],"M")
            ret[n]=(w*x).sum(); co[n]=.0025*(w.sub(prev,fill_value=0).abs().sum() if prev is not None else 1.)
            prev=w*(1+x)/(1+ret[n])
        out[k]=pd.Series(ret); out["c"+k]=pd.Series(co)
    return pd.DataFrame(out)

_V={}
def vint(mk):
    a={"US":"USA","KR":"KOR"}[mk]
    if a not in _V:
        X=pd.read_pickle(W/f"vint_{a}.pkl"); _V[a]=X
    return _V[a]

def state(x,k=1,mode="4"):
    up=(x-x.shift(k)>0).astype(int); hi=(x>=100).astype(int); ok=x.notna()&x.shift(k).notna()
    s={"4":2*hi+up,"dir":up,"lev":hi}[mode].where(ok)
    # 2*hi+up : 0 수축(<100 하락) 1 회복(<100 상승) 2 둔화(>=100 하락) 3 확장
    return s

def cli_hist(mk,t,k=1,mode="4"):
    """월말 t 에 알 수 있는 발표판으로 과거 전 기간 분류. 색인 = 판단 월(발표 지연을 그대로 둠)."""
    X=vint(mk); key=(id(X),t,k,mode)
    if key not in _C: _C[key]=_hist(X,t,k,mode)
    s=_C[key]; return None if s is None else s.copy()
_C={}
def _hist(X,t,k,mode):
    e=X.columns[X.columns<=t]
    if not len(e): return None
    x=X[e[-1]].dropna(); lag=(t-x.index[-1]).n; s=state(x,k,mode); s.index=s.index+lag
    return s

def curve_state(d,mode="inv"):
    c=d["CURVE"]
    if mode=="inv": return (c<0).astype(float).where(c.notna())
    if mode=="med": m=c.expanding(24).median(); return (c<m).astype(float).where(m.notna())     # 1=평평
    if mode=="slope": q=c-c.shift(6); return (q>0).astype(float).where(q.notna())                # 1=벌어짐

def run(mk,d,src="cli",k=1,mode="4",cmode=None,minobs=24,tilt=1.0,score="mean",thr=0.0,window=None,cash=False,vol=False,shift=0,start=None,fixed=None,cost=1.0,avg=None,lagx=0):
    """반환 DataFrame(net, gross, wV, regime). 월 t 말 판단 → t+1 월 수익."""
    cmode=cmode or ("inv" if mk=="US" else "med"); a,_,_,z=SPLIT[mk]; a=pd.Period(start or a,"M"); z=pd.Period(z,"M")
    V,M=d.V-d.cV*cost,d.M-d.cM*cost
    if vol:   # 팩터별 최근 12개월 변동성으로 크기 맞춤(최대 2배), 평균 변동성은 과거 확장 창
        # 미국 롱숏: 0.3~2배. 한국 롱온리: 빌리지 않음(최대 1배), 줄인 몫은 무위험 금리. 크기 조절 비용 포함
        hi,uc=(1.,.0025) if mk=="KR" else (2.,.0020); rf0=d.RF.fillna(0.) if mk=="KR" else 0.
        f=lambda s:(s.expanding(24).std()/s.rolling(12).std()).clip(.3,hi).shift(1).fillna(1.)
        g1,g2=f(V),f(M); V,M=V*g1+(1-g1)*rf0-uc*cost*g1.diff().abs().fillna(0.),M*g2+(1-g2)*rf0-uc*cost*g2.diff().abs().fillna(0.)
    D=(V-M); cs=curve_state(d,cmode); idx=d.index; out=[]; pw=.5
    for n in idx[(idx>=a)&(idx<=z)]:
        t=n-1
        if src in("cli","both"):
            h=cli_hist(mk,t-lagx,k,mode)
            if h is None: s=None
            else:
                if lagx: h.index=h.index+lagx
                s=h
        if src=="curve": s=cs.copy(); s=s.shift(lagx)
        if src=="both" and s is not None: s=(s*2+cs.reindex(s.index)).dropna()
        if shift and s is not None:           # 가짜 레짐: 시간축으로 돌려 붙임
            q=s.loc[:t].dropna(); s=pd.Series(np.roll(q.values,shift%len(q)),index=q.index)
        w=.5; g=np.nan
        if s is not None and t in s.index and pd.notna(s[t]):
            g=s[t]; past=s.loc[:t-1]; past=past[past==g].index+1; past=past[past.isin(D.index)&(past<=t)]
            if window: past=past[past>t-window]
            x=D.loc[past].dropna()
            if len(x)>=minobs:
                m,se=x.mean(),x.std(ddof=1)/np.sqrt(len(x))
                if score=="sharpe": m=V.loc[x.index].mean()/V.loc[x.index].std()-M.loc[x.index].mean()/M.loc[x.index].std()
                if abs(m)>thr*se: w=.5+.5*tilt*np.sign(m)
        if fixed is not None: w=fixed
        out.append((n,w,g,V[n],M[n]))
    o=pd.DataFrame(out,columns=["m","wV","regime","V","M"]).set_index("m")
    if avg is not None: o["wV"]=(o.wV+avg.wV.reindex(o.index))/2
    if cash: pass
    # 바꾸는 비용: 한국 = 한쪽 0.25% x 판·산 금액(2|Δw|), 미국 롱숏 = 네 다리 x 0.10%
    u=.0050 if mk=="KR" else .0040
    dw=o.wV.diff().abs().fillna(0.); o["gross"]=o.wV*o.V+(1-o.wV)*o.M; o["net"]=o.gross-u*dw*cost; o["dw"]=dw
    o["rf"]=d.RF.reindex(o.index).fillna(0.) if mk=="KR" else 0.
    return o

def nw(y,X=None,L=3):
    y=np.asarray(y,float); X=np.ones((len(y),1)) if X is None else np.column_stack([np.ones(len(y)),X]); b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; Z=X*e[:,None]; S=Z.T@Z
    for l in range(1,L+1): g=Z[l:].T@Z[:-l]; S+=(1-l/(L+1))*(g+g.T)
    A=np.linalg.pinv(X.T@X); return b,b/np.sqrt(np.diag(A@S@A))
def sh(x): x=x.dropna(); return x.mean()/x.std(ddof=1)*12**.5
def perf(o,seg=None,bench=None):
    if seg: o=o.loc[seg[0]:seg[1]]
    r=o.net; q=(1+r).cumprod(); x=dict(연수익=q.iloc[-1]**(12/len(r))-1,변동성=r.std()*12**.5,샤프=sh(r-o.rf),낙폭=(q/q.cummax().clip(lower=1)-1).min(),t=nw(r-o.rf)[1][0],전환회=int((o.dw>.01).sum()),달=len(r))
    if bench is not None:
        b=bench.net.reindex(r.index); a=r-b; x.update(초과연=a.mean()*12,초과t=nw(a)[1][0] if a.std()>0 else 0.,초과샤프=sh(a) if a.std()>0 else 0.)
    return x
def touch(stage):
    pass
