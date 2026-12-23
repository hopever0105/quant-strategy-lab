import re; s=open("real.py",encoding="utf-8").read(); s=s[:s.index("# 원래 바탕을")]; exec(s)
W6={d:pd.Series(tilt(b.values,score([M[k] for k in F],d.to_period("M"),b.index)),b.index) for d,b in B.items()}; r1=run(W6,px,live,.0025)[0]; x=(r1-i1).dropna(); y=pd.DataFrame({"실제구성바탕":x.groupby(x.index.year).sum()*100})
i3=run(B,px,live,.0075)[0]; z=(run(W6,px,live,.0075)[0]-i3).dropna(); print("비용 3배 전체",round(z.mean()*1200,2),"t",round(tstat(z),2),"2015~",round(z["2015":].mean()*1200,2)); x.to_csv(MY/"results/6_실제구성_월초과.csv",encoding="utf-8-sig")
ds=list(B); Z={d:pd.Series(score([M[k] for k in F],d.to_period("M"),b.index),b.index) for d,b in B.items()}; p=np.nanmean([Z[a].reindex(Z[b].index).corr(Z[b]) for a,b in zip(ds[:-1],ds[1:])]); print("지속성",round(p,3)); ci={c:i for i,c in enumerate(use)}; O2=[]
for q in range(200):
    g=np.random.default_rng(7000+q); v=g.standard_normal(len(use)); w={}
    for d,b in B.items(): v=p*v+(1-p*p)**.5*g.standard_normal(len(use)); u=v[[ci[c] for c in b.index]]; w[d]=pd.Series(tilt(b.values,2*(rankdata(u)-.5)/len(u)-1),b.index)
    e=(run(w,px,live,.0025)[0]-i1).dropna(); O2.append((e.mean()*1200,e["2015":].mean()*1200))
O2=pd.DataFrame(O2,columns=["전체","2015~"]); O2.to_csv(MY/"results/7_실제구성_무작위.csv",index=False,encoding="utf-8-sig"); print(O2.describe(percentiles=[.05,.5,.95]).round(2).to_string()); print("진짜가 이긴 비율",(O2["전체"]<x.mean()*1200).mean(),(O2["2015~"]<x["2015":].mean()*1200).mean())
s=open("kr.py",encoding="utf-8").read(); s=s[:s.index("# 거래소 등락률로")].replace("print(","(lambda *a,**k:None)("); exec(s); a=(run(WT["6개 평균"],px,live,.0025,rf)[0]-run(B,px,live,.0025,rf)[0]).dropna(); y=pd.concat([(a.groupby(a.index.year).sum()*100).rename("우리지수바탕"),y],axis=1); y.to_csv(MY/"results/6_해마다_6개평균.csv",encoding="utf-8-sig"); print(y.round(1).T.to_string())
