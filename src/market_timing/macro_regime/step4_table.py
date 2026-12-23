# -*- coding: utf-8 -*-
"""레짐별 팩터 성과표(이 항목의 판단 기준): 실시간 판 / 최신 개정판(같은 지연) / 최신 개정판(지연 없음) 비교, 금리차, 지수 보유, 발표판 개정으로 바뀐 달."""
from mr_lib import *
rows=[]; info=[]; latest=pd.read_pickle(W/"cli_latest.pkl")
def tab(mk,src,s,D,cols,a,z):
    s=s.loc[a:z].dropna()
    for g in sorted(s.unique()):
        i=s[s==g].index+1; ep=int((s==g).astype(int).diff().eq(1).sum()+(s.iloc[0]==g))
        for c in cols:
            x=D[c].reindex(i).dropna(); rows.append(dict(시장=mk,분류=src,국면=g,팩터=c,달=len(x),묶음=ep,연평균=x.mean()*12,t=nw(x)[1][0],샤프=sh(x)))
    X=pd.get_dummies(s).astype(float).iloc[:,1:]
    for c in cols:
        y=D[c].reindex(s.index+1); y.index=s.index; ok=y.notna(); Y=y[ok].values; Z=np.column_stack([np.ones(ok.sum()),X[ok].values]); r1=Y-Z@np.linalg.lstsq(Z,Y,rcond=None)[0]; r0=Y-Y.mean(); k=X.shape[1]; from scipy import stats; F=((r0@r0-r1@r1)/k)/(r1@r1/(len(Y)-k-1)); rows.append(dict(시장=mk,분류=src,국면="차이 F검정 p",팩터=c,달=len(Y),t=stats.f.sf(F,k,len(Y)-k-1)))
for mk in("US","KR"):
    d=load(mk).copy(); a,_,_,z=SPLIT[mk]; ar=(mk=="US" and "USA") or "KOR"
    if mk=="KR": d["시장초과"]=d.MKT-d.RF; d["가치롱숏"]=d.V-d.VL; d["모멘텀롱숏"]=d["M"]-d.ML; d["가치-모멘텀"]=d.V-d.M; cols=["시장초과","가치롱숏","모멘텀롱숏","가치-모멘텀"]
    else: d["시장초과"]=d.MKT; d["가치롱숏"]=d.HML; d["모멘텀롱숏"]=d.MOM; d["가치-모멘텀"]=d.HML-d.MOM; cols=["시장초과","가치롱숏","모멘텀롱숏","가치-모멘텀","SMB","RMW","CMA"]
    t=pd.period_range(max(pd.Period(a,"M")-1,vint(mk).columns[0]),pd.Period(z,"M")-1,freq="M")
    rt=pd.Series({q:cli_hist(mk,q).reindex([q]).iloc[0] for q in t}).map(NAMES)
    L=state(latest[ar]); lag=pd.Series({q:(q-(lambda X:X[X.columns[X.columns<=q][-1]].dropna().index[-1])(vint(mk))).n for q in t})
    same=pd.Series({q:L.get(q-int(lag[q]),np.nan) for q in t}).map(NAMES); now=L.reindex(t+1).set_axis(t).map(NAMES)
    tab(mk,"CLI 실시간 발표판",rt,d,cols,a,z); tab(mk,"CLI 최신 개정판(같은 발표 지연)",same,d,cols,a,z); tab(mk,"CLI 최신 개정판(지연 없음, 매매 불가)",now,d,cols,a,z)
    info.append((mk,"실시간 판과 최신 개정판의 국면이 같은 달",(rt==same).mean())); dr=lambda s:s.isin(["회복","확장"]); info.append((mk,"방향이 같은 달",(dr(rt)==dr(same)).mean())); info.append((mk,"국면 한 번 지속 개월(실시간/최신)",len(rt)/((rt!=rt.shift()).sum()),len(same)/((same!=same.shift()).sum())))
    st="1962-01" if mk=="US" else a
    if mk=="US": tab(mk,"CLI 최신 개정판(같은 지연 2개월) 1962~",state(latest[ar]).shift(2,freq="M").map(NAMES),d,cols,st,z)
    for m,(n0,n1) in {"inv":("정상","역전"),"med":("가파름","평평"),"slope":("좁아짐","벌어짐")}.items():
        if mk=="KR" and m=="inv": continue
        tab(mk,"금리차 "+m,curve_state(d,m).map({0:n0,1:n1}),d,cols,st,z)
    # 지수 타이밍 짧은 확인(미국): 나쁜 국면이면 현금
    if mk=="US":
        for n,s in {"역전이면 현금":curve_state(d,"inv")==0,"실시간 CLI 하락이면 현금":dr(rt),"역전이고 CLI 하락이면 현금":~((curve_state(d,"inv").reindex(t)==1)&~dr(rt))}.items():
            s=s.reindex(t).astype(float); s.index=s.index+1; r=(d.MKT.reindex(s.index)*s-.001*s.diff().abs().fillna(0)); b=d.MKT.reindex(s.index); bb,tt=nw(r,b.values); info.append((mk,f"지수 타이밍 {n}: 샤프/보유 샤프/알파 연/t",sh(r),sh(b),bb[0]*12,tt[0]))
        c=(curve_state(d.loc["1962":],"inv")); info.append((mk,"역전 묶음 수 1962~ / 2001~",int(c.diff().eq(1).sum()),int(c.loc["2001":].diff().eq(1).sum())))
T=pd.DataFrame(rows); T.to_csv(RES/"4_regime_table.csv",index=False,encoding="utf-8-sig"); pd.DataFrame(info).to_csv(RES/"4_info.csv",index=False,encoding="utf-8-sig")
T["표시"]=np.where(T.연평균.notna(),(T.연평균*100).round(1).astype(str)+"%("+T.t.round(1).astype(str)+")","p="+T.t.round(2).astype(str))
for (m,s),g in T.groupby(["시장","분류"],sort=False): x=g.pivot(index="국면",columns="팩터",values="표시"); x.insert(0,"달/묶음",g[g.팩터=="시장초과"].set_index("국면").apply(lambda r:f"{r.달}/{r.묶음}",axis=1)); print("==",m,s);print(x.to_string())
for i in info: print(*[round(v,3) if isinstance(v,float) else v for v in i])
