"""최종 검증(검증 구간은 여기서 한 번). 인자 A=본표·연도별·깎은 샤프 / B=강건성 / C=무작위 대조·요인 회귀"""
from step2_rounds import *
sys.path.insert(0,str(STRAT/"ga_rule_search")); from lib import deflated_sharpe
J=json.load(open(RES/"final_cfg.json",encoding="utf-8")); cfg=J["cfg"]; SEG={"학습":("2001-01-01",SPLIT[0]),"검증":(SPLIT[1],"2026-12-31"),"전체":("2001-01-01","2026-12-31")}
def allw(cfg):
    """같은 거름망·비중, 추세 규칙만 뺌(구간 안 전 종목)"""
    global ST
    old=dict(ST); ST.clear(); ST["전부"]=np.ones(RK.shape,bool); w=weights({k:v for k,v in cfg.items() if k!="rules"}); ST.clear(); ST.update(old); return w
def pw(w,cfg,**k): return port(mk,w>0,step=cfg.get("step",1),regime=G[cfg["reg"]] if cfg.get("reg") else None,wmat=w.astype(float),**k)
if __name__=="__main__":
    a=sys.argv[1]; out=[]; ew=base(cfg); fin=run(cfg); ctl=pw(allw(cfg),cfg)
    def add(nm,p,b=ew,ctlp=None):
        for g,s in SEG.items():
            o=dict(설정=nm,구간=g,**stat(mk,p,b,s))
            if ctlp is not None: x=(monthly(p["r"])-monthly(ctlp["r"])).loc[s[0]:s[1]]; z=nw(x.values); o.update(대조초과=x.mean()*12,대조초과t=z.tvalues[0])
            out.append(o)
    if a=="A":
        add("최종",fin,ew,ctl); add("대조: 추세 규칙만 뺌",ctl); add("구간 전 종목 동일가중",ew); add("기본(규칙 8개 묶음)",run({}))
        add("최종에서 거름망 뺌(신고가형 3규칙+국면만)",run(dict(rules=NEW,reg=200)))
        for b in((1,200),(501,1000),(1,500)):
            c={**cfg,"band":b}; q=pw(allw(c),c); add(f"최종 규칙 {b[0]}~{b[1]}위",run(c),base(c),q); add(f"대조(규칙 뺌) {b[0]}~{b[1]}위",q,base(c))
        n=J["trials"]
        for g,s in SEG.items():
            x=(fin["r"]-mk["rf"].reindex(fin["r"].index)).loc[s[0]:s[1]]; print("깎은 샤프",g,[round(v,3) for v in deflated_sharpe(x,J["sr"],n)])
            y=(fin["r"]-ctl["r"]).loc[s[0]:s[1]]; print("  대조 대비",[round(v,3) for v in deflated_sharpe(y,J["sr"],n)])
        f=lambda r:(1+r).groupby(r.index.year).prod()-1; Y=pd.DataFrame({"최종":f(fin["r"]),"규칙 뺀 대조":f(ctl["r"]),"구간 동일가중":f(ew["r"]),"코스피":f(mk["bench"].reindex(ew["r"].index))}); Y.to_csv(RES/"3_yearly.csv",encoding="utf-8-sig"); print((Y*100).round(1).to_string())
        pd.to_pickle(dict(fin=fin,ctl=ctl,ew=ew,base=run({})),W/"final.pkl"); s=fin["r"].sort_values(); print("일수익 하위5",s.head().round(4).to_dict(),"상위5",s.tail().round(4).to_dict(),"변동성배수",fin["r"].std()/mk["bench"].reindex(fin["r"].index).std())
        xc=(monthly(fin["r"])-monthly(ctl["r"])); k=int(len(xc)*.05); print("대조 대비 상위 5% 달 제거 연",xc.sort_values()[:-k].mean()*12,"전체",xc.mean()*12)
    if a=="B":
        cs={"비용 2배":(cfg,dict(cost=mk["cost"]*2)),"1개월 늦춤":None}
        add("비용 2배",run(cfg,cost=.005),base(cfg),pw(allw(cfg),cfg,cost=.005))
        for nm,c in {"지수 150→100일선":dict(reg=100),"국면 없음":dict(reg=None),"규칙 8개":dict(rules=None),"55일 신고가만":dict(rules=NEW[:1]),"52주 신고가만":dict(rules=NEW[1:2]),"추세 템플릿만":dict(rules=NEW[2:]),"급등 제외 뺌":dict(nospike=None),"변동성 거름 뺌":dict(novol=None),"회전율 거름 뺌":dict(noturn=None),"분기 교체":dict(step=3),"201~350위":dict(band=(201,350)),"351~500위":dict(band=(351,500)),"거래대금 5억":dict(adv=5e8)}.items():
            c={**cfg,**c}; q=pw(allw(c),c); add(nm,run(c),base(c),q)
    if a=="C":
        w=allw(cfg); wf=weights(cfg); rng=np.random.default_rng(0); me=[int(idx.get_loc(d)) for d in month_ends(idx)]; me=np.array(me); R0=[]
        z=lambda p,s:stat(mk,p,None,s)["샤프"]; real={g:z(fin,s) for g,s in SEG.items()}
        for i in range(60):
            q=np.zeros_like(w)
            for s in me:
                j=np.flatnonzero(w[s]); k=int((wf[s]>0).sum())
                if k and len(j): h=rng.choice(j,min(k,len(j)),replace=False); q[s,h]=w[s,h]
            p=pw(q,cfg); R0.append({g:z(p,s) for g,s in SEG.items()})
        R0=pd.DataFrame(R0); R0.to_csv(RES/"3_random.csv",index=False,encoding="utf-8-sig"); print("무작위 60 백분위",{g:(round(real[g],2),round(R0[g].mean(),2),round((R0[g]<real[g]).mean()*100)) for g in SEG})
        m=mk["C"].ffill().pct_change(fill_method=None); L=mk["RK"].shift(1); D={}
        def ls(x,q=.3): x=pd.DataFrame(x,index=idx,columns=cols).iloc[me].reindex(idx,method="ffill").shift(2); return (m.where(x>=1-q).mean(axis=1)-m.where(x<=q).mean(axis=1))
        D["모멘텀"]=ls(F["mom"]); D["저변동"]=-ls(F["vol"]); D["저회전"]=-ls(F["turn"]); D["중형-대형"]=m.where((L>200)&(L<=500)).mean(axis=1)-m.where(L<=200).mean(axis=1); D["시장"]=mk["bench"]-mk["rf"]
        X=monthly(pd.DataFrame(D).fillna(0).loc[fin["r"].index[0]:]); 
        for nm,p in(("최종",fin),("규칙 뺀 대조",ctl)):
            for g,s in SEG.items():
                y=(monthly(p["r"])-monthly(mk["rf"].reindex(p["r"].index))).loc[s[0]:s[1]]; f=nw(y.values,X.loc[y.index].values); print(nm,g,"알파 연",round(f.params[0]*12,4),"t",round(f.tvalues[0],2),dict(zip(D,f.params[1:].round(2))))
        on=pd.Series(G[200],index=idx).shift(1); x=fin["r"]-ctl["r"]; print("국면 위 대조 대비 일 연율",x[on.reindex(x.index)==True].mean()*252)
    if out: O=pd.DataFrame(out); O.to_csv(RES/f"3_{a}.csv",index=False,encoding="utf-8-sig"); print(O[[c for c in["설정","구간","연수익","샤프","낙폭","회전율","종목수","알파t","구간초과","구간초과t","대조초과","대조초과t","이긴해"] if c in O]].round(3).to_string())
