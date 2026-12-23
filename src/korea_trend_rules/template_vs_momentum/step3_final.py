"""검증 구간은 여기서 처음 봄. A_KR|A_US 본표·강건성, C_KR|C_US 짝 무작위 60, S 스패닝 회귀"""
from pf import *
a=sys.argv[1]; J=json.load(open(RES/"cfg.json",encoding="utf-8")); cfg=J["cfg"]; kind,_,nm=a.partition("_"); init((nm,) if nm else ("KR","US")); out=[]
if nm: mk,ME,X=D[nm]; B=ew(nm)
def alt(s,c=cfg):
    """최종과 같은 달·같은 종목 수를 같은 저변동 풀에서 순위로 고름(템플릿 조건 없음)"""
    fk=[]
    for i in range(len(ME)):
        n=int(pick(X,i,c).sum()); ok=X["U"][i]&(X["vol"][i]<=.8 if c.get("novol") else True); z={"mom":X["mom"][i],"hi":X["hi"][i],"both":X["mom"][i]+X["hi"][i]}[s]; z=np.where(ok,np.nan_to_num(z,nan=-1),-9); m=np.zeros(len(ok),bool); m[np.argsort(-z,kind="stable")[:n]]=True; fk.append(m&ok)
    return fk
if kind=="A":
    ALT={s:run(nm,cfg,fake=alt(s)) for s in("mom","hi","both")}; FIN=run(nm,cfg)
    def add(n_,p,ct=None):
        for g,s in SEG.items():
            o=dict(시장=nm,설정=n_,구간=g,**stat(mk,p,B,s))
            if ct is not None: x=(monthly(p["r"])-monthly(ct["r"])).loc[s[0]:s[1]].dropna(); z=nw(x.values); o.update(대조초과=x.mean()*12,대조초과t=z.tvalues[0])
            out.append(o)
    add("최종(템플릿+저변동+100일선)",FIN,ALT["both"]); [add("같은 수를 "+l,ALT[s]) for s,l in(("mom","12-1로"),("hi","52주 고점으로"),("both","두 순위 합으로"))]
    add("처음 판",run(nm,{})); add("저변동 풀 전체+국면",run(nm,cfg,fake=[X["U"][i]&(X["vol"][i]<=.8) for i in range(len(ME))])); add("유니버스 동일가중",B)
    V=[[pick(X,i,cfg),f] for i,f in enumerate(alt("both"))]; print(nm,"템플릿과 두 순위 합 종목 겹침",round(np.mean([(p&q).sum()/max(1,p.sum()) for p,q in V]),3))
    only=run(nm,cfg,fake=[p&~q for p,q in V]); oth=run(nm,cfg,fake=[q&~p for p,q in V]); add("템플릿만 고른 종목",only,oth); add("순위만 고른 종목",oth)
    for k,c,co in(("비용 2배",cfg,mk["cost"]*2),("국면 200일선",{**cfg,"reg":200},None),("국면 없음",{**cfg,"reg":0},None),("변동성 거름 뺌",{**cfg,"novol":None},None),("분기 교체",{**cfg,"step":3},None),("변동성 역수",{**cfg,"iv":1},None),("고점 75% 조건 뺌",{**cfg,"drop":6},None)): add("강건: "+k,run(nm,c,cost=co),run(nm,c,cost=co,fake=alt("both",c)))
    for g,s in SEG.items(): r=(FIN["r"]-mk["rf"].reindex(FIN["r"].index)).loc[s[0]:s[1]]; print(nm,"깎은 샤프",g,[round(v,2) for v in deflated_sharpe(r,J["sr"],J["trials"])],"순위 대비",[round(v,2) for v in deflated_sharpe((FIN["r"]-ALT["both"]["r"]).loc[s[0]:s[1]],J["sr"],J["trials"])])
    y=lambda r:(1+r).groupby(r.index.year).prod()-1; Y=pd.DataFrame({"최종":y(FIN["r"]),"두순위합":y(ALT["both"]["r"]),"원래판":y(run(nm,{})["r"]),"동일가중":y(B["r"]),"지수":y(mk["bench"].reindex(FIN["r"].index))}); Y.to_csv(RES/f"3_yearly_{nm}.csv",encoding="utf-8-sig"); print((Y*100).round(1).to_string())
    s=FIN["r"].sort_values(); print("하위5",{str(k.date()):round(v,3) for k,v in s.head().items()},"상위5",{str(k.date()):round(v,3) for k,v in s.tail()[::-1].items()},"변동성배수",round(s.std()/mk["bench"].reindex(s.index).std(),2))
    pd.to_pickle(dict(fin=FIN["r"],both=ALT["both"]["r"],mom=ALT["mom"]["r"],hi=ALT["hi"]["r"],orig=run(nm,{})["r"],ew=B["r"],rf=mk["rf"],bench=mk["bench"]),W/f"final_{nm}.pkl")
    O=pd.DataFrame(out); O.to_csv(RES/f"3_A_{nm}.csv",index=False,encoding="utf-8-sig"); print(O[["설정","구간","연수익","샤프","낙폭","회전율","종목수","알파t","구간초과","구간초과t","대조초과","대조초과t","이긴해"]].round(3).to_string())
if kind=="C":
    # 12-1 5분위 × 52주 고점 5분위 칸마다 최종과 같은 수를 저변동 풀에서 무작위로(템플릿 통과 여부 무시)
    q=lambda x:np.clip(np.ceil(np.nan_to_num(x,nan=0)*5),1,5).astype(int); cell=q(X["mom"])*6+q(X["hi"]); R0=[]; P=[pick(X,i,cfg) for i in range(len(ME))]
    for sd in range(60):
        rng=np.random.default_rng(sd); fk=[]
        for i in range(len(ME)):
            ok=X["U"][i]&(X["vol"][i]<=.8); m=np.zeros(len(ok),bool)
            for c in np.unique(cell[i][P[i]]): j=np.flatnonzero(ok&(cell[i]==c)); m[rng.choice(j,int((P[i]&(cell[i]==c)).sum()),replace=False)]=True
            fk.append(m)
        p=run(nm,cfg,fake=fk); R0.append({g:stat(mk,p,None,s)["샤프"] for g,s in SEG.items()})
    R0=pd.DataFrame(R0); R0.to_csv(RES/f"3_random_{nm}.csv",index=False); f=run(nm,cfg); print(nm,{g:(round(stat(mk,f,None,s)["샤프"],2),"평균",round(R0[g].mean(),2),"백분위",round((R0[g]<stat(mk,f,None,s)["샤프"]).mean()*100)) for g,s in SEG.items()})
if kind=="S":
    for nm in("KR","US"):
        P=pd.read_pickle(W/f"final_{nm}.pkl"); M={k:monthly(v) for k,v in P.items()}; rf=M["rf"]; mkt=M["bench"]-rf
        for y,xs in(("fin",["mkt"]),("fin",["mkt","both"]),("fin",["mkt","mom","hi"]),("both",["mkt","fin"]),("hi",["mkt","fin"]),("mom",["mkt","fin"])):
            for g,s in SEG.items():
                Y=(M[y]-rf).loc[s[0]:s[1]].dropna(); A=pd.DataFrame({x:mkt if x=="mkt" else M[x]-rf for x in xs}).loc[Y.index]; f=nw(Y.values,A.values); out.append(dict(시장=nm,종속=y,설명="+".join(xs),구간=g,알파연=f.params[0]*12,t=f.tvalues[0],R2=f.rsquared,베타=str(f.params[1:].round(2).tolist())))
    O=pd.DataFrame(out); O.to_csv(RES/"3_spanning.csv",index=False,encoding="utf-8-sig"); print(O.round(3).to_string())
