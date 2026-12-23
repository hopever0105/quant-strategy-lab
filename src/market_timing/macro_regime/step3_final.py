# -*- coding: utf-8 -*-
"""최종: 검증 구간을 여기서 1번만 본다. 성과·깎은 샤프·연도별·강건성·대조·요인 회귀·레짐표."""
from mr_lib import *
import json
from scipy import stats
from concurrent.futures import ThreadPoolExecutor
touch("3단계 최종 검증"); J=json.load(open(RES/"final_cfg.json",encoding="utf-8")); cfg=J["cfg"]; N=J["시도"]; tsr=pd.read_pickle(W/"trial_sr.pkl")
def dsr(x,mk):
    x=x.dropna(); s=x.mean()/x.std(ddof=1); v=np.var(np.array(tsr[mk])/12**.5,ddof=1); g=.5772156649
    m=v**.5*((1-g)*stats.norm.ppf(1-1/N)+g*stats.norm.ppf(1-1/(N*np.e))); se=((1-stats.skew(x)*s+(stats.kurtosis(x,fisher=False)-1)/4*s*s)/(len(x)-1))**.5
    return (s-m)*12**.5,stats.norm.cdf((s-m)/se)
allp=[];ex=[];yr={};fin={}
for mk in("US","KR"):
    d=load(mk); a,b,c,z=SPLIT[mk]; seg={"학습":(a,b),"검증":(c,z),"전체":(a,z)}
    o=run(mk,d,**cfg); fx=run(mk,d,fixed=.5); fv=run(mk,d,fixed=.5,vol=cfg.get("vol",False)); base=run(mk,d,src="cli")
    novol={k:v for k,v in cfg.items() if k!="vol"}
    S={"최종":o,"반반 고정":fx,"반반+같은 변동성 맞춤":fv,"가치만":run(mk,d,fixed=1.),"모멘텀만":run(mk,d,fixed=0.),"기본 CLI 4국면":base,"기본 금리차":run(mk,d,src="curve"),"최종에서 변동성 맞춤 뺌":run(mk,d,**novol)}
    fin[mk]=S; pd.to_pickle(S,W/f"final_{mk}.pkl")
    for n,x in S.items():
        for g,s in seg.items(): 
            p=perf(x,s,None if n=="반반 고정" else fx); e=perf(x,s,None if n.startswith("반반") else fv); p["초과연_같은맞춤"]=e.get("초과연"); p["t_같은맞춤"]=e.get("초과t"); allp.append(dict(시장=mk,설정=n,구간=g,**p))
    for g,s in seg.items():
        q,pr=dsr((o.net-o.rf).loc[s[0]:s[1]],mk); ex.append((mk,"깎은 샤프/확률 "+g,q,pr)); 
        q,pr=dsr((o.net-fv.net).loc[s[0]:s[1]],mk); ex.append((mk,"같은 맞춤 반반 대비 초과의 깎은 샤프/확률 "+g,q,pr))
    # 강건성
    var={"비용 2배":dict(cost=2.),"신호 1개월 더 늦게":dict(lagx=1),"방향 3개월":dict(k=3),"방향 9개월":dict(k=9),"방향 12개월":dict(k=12),"15년 창":dict(window=180),"확장 창":dict(window=None),"표본 48개월":dict(minobs=48)}
    for n,v in var.items():
        x=run(mk,d,**{**cfg,**v}); f2=run(mk,d,fixed=.5,vol=cfg.get("vol",False),cost=v.get("cost",1.)); p=perf(x,seg["검증"],f2); p2=perf(x,seg["전체"],f2); ex.append((mk,"강건성 "+n+" (검증 샤프/초과 t | 전체 초과 t)",p["샤프"],p["초과t"],p2["초과t"]))
    h=len(o)//2
    for n,s in {"앞 절반":(o.index[0],o.index[h-1]),"뒤 절반":(o.index[h],o.index[-1]),"2026 제외 검증":(c,"2025-12"),"2025~ 제외 검증":(c,"2024-12")}.items(): p=perf(o,s,fv); ex.append((mk,"기간 "+n+" (샤프/초과 t | 초과 연)",p["샤프"],p["초과t"],p["초과연"]))
    # 가짜 레짐: 시간축으로 돌리기
    sh_=np.linspace(13,300,60).astype(int); 
    fk=[perf(run(mk,d,**{**cfg,"shift":int(k)}),seg["전체"],fv) for k in sh_]; mine=perf(o,seg["전체"],fv)
    fa=np.array([f["초과연"] for f in fk]); ex.append((mk,"가짜 레짐 60개 (내 초과 연 | 가짜 평균 | 내 백분위)",mine["초과연"],fa.mean(),(fa<mine["초과연"]).mean())); pd.Series(fa).to_pickle(W/f"fake_{mk}.pkl")
    # 판정 정확도: 고른 팩터가 다음 달 이긴 비율
    hit=((o.wV>.5)==(o.V>o.M))[o.wV!=.5]; ex.append((mk,"고른 팩터가 이긴 달 비율(전체/검증)",hit.mean(),hit.loc[c:].mean()))
    ex.append((mk,"가치 고른 달 비율(전체/검증)",(o.wV>.5).mean(),(o.wV>.5).loc[c:].mean()))
    # 요인 회귀
    X=d[["MKT","SMB","HML","MOM","RMW","CMA"]] if mk=="US" else pd.DataFrame({"MKT":d.MKT-d.RF,"유니버스-시장":d.U-d.MKT,"가치롱숏":d.V-d.VL,"모멘텀롱숏":d["M"]-d.ML})
    for g,s in seg.items():
        y=(o.net-o.rf).loc[s[0]:s[1]]; x=X.reindex(y.index).astype(float); ok=x.notna().all(axis=1)&y.notna(); bb,tt=nw(y[ok],x[ok].values); ex.append((mk,f"요인 회귀 {g} 알파 연/t | "+" ".join(f"{k}:{v:.2f}({t:.1f})" for k,v,t in zip(x.columns,bb[1:],tt[1:])),bb[0]*12,tt[0]))
    # 상위 5% 달 제거
    act=(o.net-fv.net); k=int(np.ceil(len(act)*.05)); ex.append((mk,"초과수익 상위 5% 달 빼면 (연 초과 전/후)",act.mean()*12,act.sort_values().iloc[:-k].mean()*12))
    y=pd.DataFrame({n:(1+x.net).groupby(x.index.year).prod()-1 for n,x in S.items() if n in("최종","반반 고정","반반+같은 변동성 맞춤","가치만","모멘텀만")}); y["지수"]=(1+d.MKT.reindex(o.index)+(d.RF.reindex(o.index) if mk=="US" else 0)).groupby(o.index.year).prod()-1; y["가치비중"]=o.wV.groupby(o.index.year).mean(); y.to_csv(RES/f"3_yearly_{mk}.csv",encoding="utf-8-sig"); yr[mk]=y
    # 200일선 국면별
    px=pd.read_pickle(W/"kospi_d.pkl") if mk=="KR" else (1+pd.read_pickle(W/"us_daily.pkl")[["FF3_Mkt-RF","FF3_RF"]].sum(axis=1)).cumprod()
    up=(px>px.rolling(200).mean()).groupby(P(px.index)).last().shift(1).reindex(o.index).astype(bool); ac=o.net-fv.net
    for n,m in(("200일선 위",up),("200일선 아래",~up)): ex.append((mk,f"국면 {n} 초과 연/t (달 {int(m.sum())})",ac[m].mean()*12,nw(ac[m])[1][0]))
A=pd.DataFrame(allp); A.to_csv(RES/"3_perf.csv",index=False,encoding="utf-8-sig"); print(A.drop(columns=["변동성","달"]).round(3).to_string())
E=pd.DataFrame(ex,columns=["시장","항목","값1","값2","값3"]); E.to_csv(RES/"3_extra.csv",index=False,encoding="utf-8-sig")
for r in E.itertuples(): print(r.시장,r.항목,*(f"{v:.3f}" for v in(r.값1,r.값2,r.값3) if pd.notna(v)))
for m,y in yr.items(): print(m);print((y*100).round(1).to_string())
