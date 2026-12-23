from lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
cl=lambda x:[x.spines[s].set_visible(False) for s in("top","right")]
L=[("1a 템플릿만","통제 없음"),("1b +12-1","+ 12-1"),("1c +52주 고점","+ 52주 고점"),("1d +둘 다","+ 둘 다"),("1e +변동성·반전·규모","+ 변동성·반전·규모")]
fg,ax=plt.subplots(1,2,figsize=(11,4),sharey=True)
for x,m,t in zip(ax,("KR","US"),("한국","미국")):
    d=pd.read_csv(RES/f"1_tests_{m}.csv"); d=d[d["변수"]=="템플릿"].set_index("시험"); v=[d.loc[k,"전체"]*100 for k,_ in L]; b=x.bar([l for _,l in L],v,color=["#2a6fbb" if d.loc[k,"전체t"]>=2 else "#9aa5b1" for k,_ in L]); x.bar_label(b,[f"{a:+.1f}%p\nt {d.loc[k,'전체t']:.1f}" for a,(k,_) in zip(v,L)],fontsize=8,padding=2); x.set_title(f"{t}: 템플릿 통과의 몫(연, 파랑 = t 2 이상)",loc="left",fontsize=11); x.axhline(0,color="#555",lw=.8); x.tick_params(axis="x",labelsize=8); x.margins(y=.18); cl(x)
fg.tight_layout(); fg.savefig(CH/"fm_template.png",dpi=150)
fg,ax=plt.subplots(1,2,figsize=(12,4.5))
for x,m,t in zip(ax,("KR","US"),("한국","미국")):
    P=pd.read_pickle(W/f"final_{m}.pkl"); i=P["fin"].index
    for k,l,c in(("fin","템플릿 + 저변동 + 100일선","#2a6fbb"),("both","같은 수를 12-1 + 52주 고점 순위로","#e08a1e"),("orig","처음 판","#7b5ea7"),("ew","유니버스 동일가중","#9aa5b1"),("bench","코스피" if m=="KR" else "SPY","#444")): x.plot((1+P[k].reindex(i)).cumprod(),label=l,color=c,lw=1.4)
    x.set_yscale("log"); x.axvline(pd.Timestamp(SPLIT[1]),color="#888",ls="--",lw=1); x.set_title(t,loc="left",fontsize=11); x.grid(alpha=.25); x.legend(frameon=False,fontsize=8)
fg.tight_layout(); fg.savefig(CH/"equity.png",dpi=150)
fg,ax=plt.subplots(1,2,figsize=(11,3.8))
for x,m,t in zip(ax,("KR","US"),("한국","미국")): d=pd.read_csv(RES/f"3_random_{m}.csv"); a=pd.read_csv(RES/f"3_A_{m}.csv"); r=a[(a["설정"].str.startswith("최종"))&(a["구간"]=="전체")]["샤프"].iloc[0]; x.hist(d["전체"],14,color="#9aa5b1"); x.axvline(r,color="#2a6fbb",lw=2); x.set_title(f"{t}: 템플릿 {r:.2f} vs 12-1·고점이 같은 무작위 종목 60번",loc="left",fontsize=10); x.set_xlabel("전체 구간 샤프"); cl(x)
fg.tight_layout(); fg.savefig(CH/"matched_random.png",dpi=150)
d=pd.read_csv(RES/"1_tests_KR.csv"); e=pd.read_csv(RES/"1_tests_US.csv"); q=lambda z:z[z["시험"].str.startswith("3c")]; fg,ax=plt.subplots(figsize=(8,4)); n=np.arange(8); ax.bar(n-.2,q(d)["전체"]*100,.38,color="#2a6fbb",label="한국"); ax.bar(n+.2,q(e)["전체"]*100,.38,color="#e08a1e",label="미국"); ax.set_xticks(n); ax.set_xlabel("템플릿 조건 7개 중 충족 개수"); ax.set_ylabel("유니버스 평균 대비(연 %p)"); ax.axhline(0,color="#555",lw=.8); ax.legend(frameon=False); cl(ax); fg.tight_layout(); fg.savefig(CH/"cond_count.png",dpi=150)
