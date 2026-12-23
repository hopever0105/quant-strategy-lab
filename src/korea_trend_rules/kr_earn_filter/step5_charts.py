from lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
P=pd.read_pickle(W/"final.pkl"); mk=market("KR"); rf=mk["rf"]; S=lambda r,a,b:K.perf(r.loc[a:b],rf)["샤프"]
fg,ax=plt.subplots(1,2,figsize=(11,4.3),sharey=True); per=[("2003-05-01","2017-04-30","새로 본 구간\n(~2017-04)"),("2017-05-01","2026-12-31","이전에 시험한 구간\n(2017-05~)")]
for x,(k,t) in zip(ax,(("T","추세 템플릿"),("R","트리 순위"))):
    for i,(n,c,l) in enumerate((("orig","#9aa5b1","거름망 없음"),("A","#2a6fbb","이익 증가 거름망"))):
        v=[S(P[k][n]["r"],a if k=="T" else max(a,"2005-02-01"),b) for a,b,_ in per]; q=x.bar(np.arange(2)+(i-.5)*.36,v,.34,color=c,label=l); x.bar_label(q,fmt="%.2f",fontsize=9)
    x.set_xticks(range(2),[p[2] for p in per]); x.set_title(t,loc="left",fontsize=11); [x.spines[s].set_visible(False) for s in("top","right")]
ax[0].set_ylabel("샤프(비용 뒤)"); ax[1].legend(frameon=False); fg.tight_layout(); fg.savefig(CH/"old_vs_new_period.png",dpi=150)
A=pd.read_csv(RES/"3_A.csv"); fg,ax=plt.subplots(1,2,figsize=(11,3.8))
for x,k,t in zip(ax,"TR",("추세 템플릿","트리")): 
    d=pd.read_csv(RES/f"3_random_{k}.csv"); r=A[(A["묶음"]==t)&(A["설정"]=="최종")&(A["구간"]=="전체")]["샤프"].iloc[0]; x.hist(d["전체"],14,color="#9aa5b1"); x.axvline(r,color="#2a6fbb",lw=2); x.set_title(f"{t}: 실제 거름망 {r:.2f} vs 가짜 거름망 60개",loc="left",fontsize=11); x.set_xlabel("전체 구간 샤프")
fg.tight_layout(); fg.savefig(CH/"fake_filter.png",dpi=150)
fg,ax=plt.subplots(1,2,figsize=(12,4.5))
for x,k,t in zip(ax,"TR",("추세 템플릿","트리 순위")):
    for n,l,c in(("fin","최종(4년 흑자)","#2a6fbb"),("ctl","최종에서 이익 거름망 뺌","#e08a1e"),("A","이익 증가 거름망","#7b5ea7"),("orig","처음 판","#9aa5b1")): x.plot((1+P[k][n]["r"]).cumprod(),label=l,color=c,lw=1.4)
    x.plot((1+mk["bench"].reindex(P[k]["fin"]["r"].index)).cumprod(),label="코스피",color="#444",lw=1.2); x.set_yscale("log"); x.axvline(pd.Timestamp(SPLIT[1]),color="#888",ls="--",lw=1); x.set_title(t,loc="left",fontsize=11); x.grid(alpha=.25)
ax[0].legend(frameon=False,fontsize=9); fg.tight_layout(); fg.savefig(CH/"equity.png",dpi=150)
