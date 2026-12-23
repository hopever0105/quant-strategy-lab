# -*- coding: utf-8 -*-
import sys, json
from pathlib import Path
HERE=Path(__file__).resolve().parent; STRAT=HERE.parent; sys.path.insert(0,str(STRAT/"kr_mid_band"))
from mb_lib import *   # noqa
import mb_lib as MB
HERE=Path(__file__).resolve().parent  # mb_lib 의 HERE 가 덮어쓰지 않게 다시 정함
RES,CH,W=HERE/"results",HERE/"charts",HERE/"work"; Q=STRAT.parents[1]/"quant"
SEG={"학습":("2003-05-01",SPLIT[0]),"검증":(SPLIT[1],"2026-12-31"),"전체":("2003-05-01","2026-12-31")}
def log(s):
    print(s,flush=True)
    with open(HERE/"진행기록.md","a",encoding="utf-8") as f: f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {s}\n")
def krx_e():
    """연도(4월 말 공표) × 종목 순이익 = 시가총액 ÷ 공표 PER (0 = 적자·자료 없음)"""
    fn=W/"krx_e.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    mc=pd.read_pickle(STRAT/"dual_momentum/work/mcap_kr.pkl"); out={}
    for f in sorted((Q/"cache/larry/krx_fund").glob("*.csv")):
        d=pd.read_csv(f,dtype={"code":str}).drop_duplicates("code").set_index("code"); dt=pd.Timestamp(f.stem); m=mc.loc[mc.index[(mc.index.year==dt.year)&(mc.index.month==4)][-1]]
        per=pd.to_numeric(d.PER,errors="coerce").reindex(m.index); out[dt.year]=(m/per.where(per>0)).mask((per==0)&m.notna(),0.)
    E=pd.DataFrame(out).T; E.to_pickle(fn); return E
def earn(cols):
    """사업연도 × 종목 순이익(원). 1999~2012 = KRX 4월 말 공표값(4월 y → 사업연도 y−1), 2013~ = DART 지배주주 순이익(kr_a).
    KRX 4월 말 값은 2009년과 2015년 이후에는 아직 한 해 전 값이라(step0b) 2009년 것은 버림 → 사업연도 2008 없음."""
    E=krx_e(); K_={y-1:E.loc[y] for y in range(2000,2014) if y!=2009}
    A=pd.read_pickle(STRAT/"oneil_canslim/work/kr_a.pkl").pivot(index="fy",columns="code",values="ni")*1e8
    return pd.concat([pd.DataFrame(K_).T,A]).reindex(columns=cols).sort_index()
def flags(N,years=range(2003,2027)):
    """신호 연도 y(4월 말 ~ 다음 해 4월 말 전) 조건. 사업연도 y−1 까지 아는 최근 값 4개(2008 빠진 해는 건너뛰고 실제 햇수로 연평균)"""
    F={k:{} for k in ("A","4년 연속 증가","3년 연속 증가","1년 증가","1년 25% 증가","4년 흑자","3년 25%+흑자","3년 10%+4년 증가")}
    for y in years:
        f=[k for k in N.index if k<=y-1][-4:]; V=N.loc[f]; p=(V>0).all(); up=(V.diff().iloc[1:]>0); g=((V.iloc[-1]/V.iloc[0].where(V.iloc[0]>0)).where(V.iloc[-1]>0))**(1/(f[-1]-f[0]))-1
        g1=((V.iloc[-1]/V.iloc[-2].where(V.iloc[-2]>0)).where(V.iloc[-1]>0))**(1/(f[-1]-f[-2]))-1; u4=p&up.all()
        for k,v in {"A":u4&(g>=.25),"4년 연속 증가":u4,"3년 연속 증가":(V.iloc[1:]>0).all()&up.iloc[1:].all(),"1년 증가":(V.iloc[-2]>0)&up.iloc[-1],"1년 25% 증가":g1>=.25,"4년 흑자":p,"3년 25%+흑자":p&(g>=.25),"3년 10%+4년 증가":u4&(g>=.10)}.items(): F[k][y]=v
    return {k:pd.DataFrame(v).T.fillna(False).astype(bool) for k,v in F.items()}
def portw(mk,tg,cost=None,step=1,stop=None):
    """tg: {월말 위치 s: 비중 벡터}(합 ≤ 1, 나머지 현금). s+1 종가 교체"""
    idx=mk["C"].index; cost=mk["cost"] if cost is None else cost; R=mk.setdefault("_R",mk["C"].ffill().pct_change(fill_method=None).fillna(0.).values); ok=mk.setdefault("_ok",mk["C"].notna().values); rf=mk["rf"].values
    pos={s+1:s for i,s in enumerate(sorted(tg)) if i%step==0}; w=np.zeros(R.shape[1]); cash=1.; ret=np.zeros(len(idx)); turn=ret.copy(); cnt={}; cum=np.ones(len(w))
    for t in range(min(pos),len(idx)):
        a=np.flatnonzero(w); g=w[a]@R[t,a]+cash*rf[t]; w[a]=w[a]*(1+R[t,a])/(1+g); cash=cash*(1+rf[t])/(1+g)
        if stop and len(a):   # 교체일 종가 대비 종가 기준 손절(그날 종가)
            cum[a]*=1+R[t,a]; h=a[cum[a]<=1-stop]
            if len(h): q=w[h].sum(); g=(1+g)*(1-cost*q)-1; cash+=q; w[h]=0; turn[t]+=q/2
        if t in pos:
            cum[:]=1; x=np.where(ok[t],tg[pos[t]],0.); d=np.abs(x-w).sum(); g=(1+g)*(1-cost*d)-1; turn[t]+=d/2; w=x.copy(); cash=1-w.sum(); cnt[idx[t]]=(w>0).sum()
        ret[t]=g
    r=pd.Series(ret,index=idx).iloc[min(pos)+1:]; return dict(r=r,turn=pd.Series(turn,index=idx).reindex(r.index),n=pd.Series(cnt))
