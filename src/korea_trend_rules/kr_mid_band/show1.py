import pandas as pd,sys
d=pd.read_csv(f"results/1_event_{sys.argv[1]}.csv"); pd.set_option("display.width",250)
P=lambda x:x.map(lambda v:f"{v*100:+.2f}")
for g,x in d.groupby("순위기준"):
    print("==",g)
    for c,t in (("전체대비","전체_거래t"),("전체_날짜평균","전체_날짜t"),("구간_날짜평균","구간_날짜t"),("구간·변동성_날짜평균","구간·변동성_날짜t")):
        a=x.pivot(index="규칙",columns="구간",values=c); b=x.pivot(index="규칙",columns="구간",values=t); o=x["구간"].unique(); print(c); print((a.apply(P)+"("+b.round(1).astype(str)+")")[o].to_string())
