# -*- coding: utf-8 -*-
"""글렌 웰링 공용 모듈. 실제 매매 없음. KRX 요청 없음.

한국: DART 대량보유 보고 목록(gw_data.py 캐시) → 신규 5% 사건 → 사건 연구(보유 후 초과수익) + 사건 따라 사기 포트폴리오.
미국: SEC 13D/13G 원본 신고(gw_data.py 캐시) → 대상 회사 티커 → 같은 방식.
시세: 한국 quant/ohlc_panel.load()(dual_momentum/data.load_kr 경유, 수정주가 단절 보정), 월말 시가총액 dual_momentum/work/mcap_kr.pkl.
      미국 dual_momentum/work/us.pkl(us_price, 현재 살아 있는 종목 위주 → 생존편향).
"""
import os
import glob
import gzip
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
QUANT = Path(os.environ.get("QUANT_HOME", "quant"))
sys.path.insert(0, str(STRAT / "dual_momentum"))
sys.path.insert(0, str(QUANT))
CACHE = QUANT / "cache" / "filing_5pct_event"
import os  # noqa: E402
# 2026-11-24 22:03 생존편향 발견: DART 목록의 corp_cls 는 '지금' 상태라 이후 상장폐지된 회사는 E(기타법인)로 바뀌어 빠졌음.
# GW_FIX=1 이면 E 를 포함(종목코드가 시세 패널에 있고 진입일 가격이 있는 것만)하고 결과를 results_fix/·charts_fix/ 에 따로 저장.
FIX = os.environ.get("GW_FIX") == "1"
KR_CLASSES = ("Y", "K", "E") if FIX else ("Y", "K")
RES = HERE / ("results_fix" if FIX else "results")
CH = HERE / ("charts_fix" if FIX else "charts")
WORK = HERE / "work"
for _d in (RES, CH, WORK):
    _d.mkdir(exist_ok=True)
COST_KR = 0.0025   # 편도 0.25%
COST_US = 0.0010   # 편도 0.10%

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------ 진행 기록(규칙 8)
def touch_queue(stage):
    q = STRAT.parent / "run_queue.md"
    if not q.exists():
        return
    s = q.read_text(encoding="utf-8")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 2-18 |") and "| 실행중 " in ln:
            lines[i] = re.sub(r"\| 실행중 [^|]*\|\s*$", f"| 실행중 {now} ({stage}) strategies/filing_5pct_event |", ln)
    s2 = "\n".join(lines)
    if s2 != s:
        q.write_text(s2, encoding="utf-8")


def log(msg):
    with open(HERE / "진행기록.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {msg}\n")


class Out:
    def __init__(self):
        self.lines = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def save(self, name):
        (RES / name).write_text("\n".join(self.lines), encoding="utf-8")


# ------------------------------------------------------------------ 한국 사건
INST = ["자산운용", "투자신탁", "투자자문", "증권", "은행", "보험", "생명", "화재", "국민연금", "연금공단", "공제회", "공무원연금",
        "사학연금", "한국투자공사", "ASSET", "Asset", "MANAGEMENT", "Management", "INVESTMENT MANAGEMENT", "BlackRock", "BLACKROCK",
        "Vanguard", "VANGUARD", "Norges", "NORGES", "Bank", "BANK", "Securities", "SECURITIES", "Fidelity", "FIDELITY",
        "Capital Group", "CAPITAL GROUP", "JPMorgan", "Morgan Stanley", "Goldman", "Templeton", "Lazard", "Schroder",
        "Dimensional", "State Street", "Wellington", "Invesco", "INVESCO", "Aberdeen", "abrdn", "Matthews", "GIC", "Government of"]
PE = ["파트너스", "인베스트먼트", "캐피탈", "캐피털", "벤처", "프라이빗", "사모", "PE", "Partners", "PARTNERS", "Capital", "CAPITAL",
      "Holdings Ltd", "Fund", "FUND", "L.P.", "LP", "Limited Partnership", "에쿼티", "Equity", "EQUITY", "신기술", "엑셀러레이터"]
UNION = ["조합"]
# 한국에서 행동주의·주주제안으로 알려진 운용사·펀드(사후에 아는 이름 → 생존·선택 편향 주의, 결과기록 ⑦)
ACTIVIST = ["케이씨지아이", "KCGI", "엔케이앤코홀딩스", "얼라인파트너스", "플래쉬라이트", "차파트너스", "안다자산", "트러스톤", "시티오브런던",
            "City of London", "Elliott", "엘리엇", "밸류파트너스", "라이프자산", "머스트자산", "쿼드자산", "브이아이피자산", "VIP자산",
            "스튜어드파트너스", "에이티넘", "SC펀더멘털", "Sc Fundamental", "SC Fundamental", "Palliser", "팰리서", "오비스", "Orbis",
            "돌턴", "Dalton", "Petra", "페트라", "레오", "그로쓰힐", "한국기업거버넌스", "강성부", "베어링자산"]


def filer_type(nm):
    s = str(nm)
    if any(k in s for k in ACTIVIST):
        return "알려진행동주의"
    if any(k in s for k in UNION):
        return "투자조합"
    if any(k in s for k in INST):
        return "기관"
    if any(k in s for k in PE):
        return "사모·벤처"
    t = re.sub(r"\s", "", s)
    if re.fullmatch(r"[가-힣]{2,4}", t) and not t.endswith(("홀딩스", "산업", "전자", "건설", "물산", "제약", "통상", "상사", "기업", "개발")):
        return "개인"
    return "기타법인"


def dart_raw():
    rows = []
    for fn in sorted(glob.glob(str(CACHE / "dart" / "*.json"))):
        j = json.loads(Path(fn).read_text(encoding="utf-8"))
        rows += j.get("list", [])
    d = pd.DataFrame(rows).drop_duplicates("rcept_no")
    d["date"] = pd.to_datetime(d["rcept_dt"])
    return d


def kr_events(burn_days=730):
    """신규 5% 사건: (보고자, 종목) 쌍이 직전 burn_days 동안 보고가 없다가 처음 나온 원본(일반/약식) 보고.
    2014년 1년은 앞선 보고를 확인하는 기간(사건은 2015-01-01부터)."""
    d = dart_raw()
    d = d[d["stock_code"].fillna("").str.len() == 6]
    d = d[d["corp_cls"].isin(list(KR_CLASSES))]
    d["form"] = np.where(d["report_nm"].str.contains("약식"), "약식", "일반")
    d["orig"] = ~d["report_nm"].str.startswith("[")
    d["flr"] = d["flr_nm"].fillna("").str.replace(r"\s+", "", regex=True)
    d = d.sort_values(["date", "rcept_no"])
    d["prev"] = d.groupby(["flr", "stock_code"])["date"].shift(1)
    first = d["prev"].isna() | ((d["date"] - d["prev"]).dt.days > burn_days)
    ev = d[first & d["orig"]].copy()
    ev = ev[ev["date"] >= "2015-01-01"]
    ev["ftype"] = ev["flr_nm"].map(filer_type)
    cn = ev["corp_name"].str.replace(r"\s+", "", regex=True)
    ev["self"] = [(a in b) or (b in a) for a, b in zip(cn, ev["flr"])]
    ev = ev.rename(columns={"stock_code": "code"})
    return ev[["date", "rcept_no", "code", "corp_name", "corp_cls", "flr_nm", "flr", "form", "ftype", "self"]].reset_index(drop=True), d


# ------------------------------------------------------------------ 한국 시세·유니버스
def kr_market():
    fn = WORK / "kr_mk.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    import data as D
    import ohlc_panel
    k = D.load_kr()
    o = ohlc_panel.load(log=lambda *a: None)
    C = k["c"]
    O = o["o"].reindex(index=C.index, columns=C.columns)
    names = k["names"]
    pref = [x for x in C.columns if not str(x).endswith("0")]
    spac = names[names.fillna("").str.contains("스팩")].index.tolist()
    me = D.month_ends(C.index, "2013-01-01")
    mc = D.load_mcap_kr(me)
    idx = D.load_kospi().reindex(C.index).ffill()
    rf = D.load_rf_kr(C.index)
    first = C.apply(lambda s: s.first_valid_index())
    mk = dict(C=C, O=O, R=C.pct_change(fill_method=None), amt=k["amt"], mc=mc, idx=idx, bench=idx.pct_change().fillna(0.0),
              rf=rf, exclude=set(pref) | set(spac), names=names, first=first, breaks=k["breaks"], lim=k["lim"])
    pd.to_pickle(mk, fn)
    return mk


def bh_ew(rr):
    """월 안에서 사서 그대로 두는 동일가중(매일 다시 맞추는 동일가중의 호가 튐 상향 편향을 피함). 상장폐지 뒤는 현금(0)."""
    g = (1 + rr.fillna(0.0)).cumprod()
    v = g.mean(axis=1)
    return v / v.shift(1).fillna(1.0) - 1


def kr_deciles(mk, start="2014-12-01"):
    """월말 시가총액 10분위(우선주·스팩 제외, 60일 평균 거래대금 1억 원 이상). 다음 달 일간 동일가중 분위 수익 → 크기 맞춘 벤치마크.
    반환: dec(월말×종목 분위 1~10), bench_dec(날짜×분위 일간수익), ew(날짜 일간 전체 동일가중)"""
    fn = WORK / "kr_dec2.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    C, R, mc = mk["C"], mk["R"], mk["mc"]
    adv = mk["amt"].rolling(60, min_periods=20).mean()
    me = [t for t in mc.index if t >= pd.Timestamp(start)]
    dec = {}
    bd = pd.DataFrame(np.nan, index=C.index, columns=range(1, 11))
    ew = pd.Series(np.nan, index=C.index)
    cols_ok = [c for c in C.columns if c not in mk["exclude"]]
    for a, b in zip(me, me[1:] + [C.index[-1] + pd.Timedelta(days=1)]):
        m = mc.loc[a].reindex(cols_ok)
        if a in adv.index:
            m = m[(adv.loc[a].reindex(m.index) >= 1e8)]
        m = m[m > 0].dropna()
        m = m[C.loc[a].reindex(m.index).notna()]
        if len(m) < 100:
            continue
        q = pd.qcut(m.rank(method="first"), 10, labels=range(1, 11)).astype(int)
        dec[a] = q
        days = R.index[(R.index > a) & (R.index <= b)]
        rr = R.loc[days, q.index].clip(-0.95, 3.0)
        for k in range(1, 11):
            bd.loc[days, k] = bh_ew(rr[q.index[q == k]])
        ew.loc[days] = bh_ew(rr)
    out = dict(dec=pd.DataFrame(dec).T, bench_dec=bd, ew=ew)
    pd.to_pickle(out, fn)
    return out


def kr_factors(mk, D10):
    """시장(코스피−무위험)·규모(작은 3분위−큰 3분위)·12-1 모멘텀·1개월 반전, 유니버스 = 분위 표의 종목, 월말 형성 다음 달 일간"""
    fn = WORK / "kr_fac2.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    C, R, mc = mk["C"].ffill(), mk["R"], mk["mc"]
    dec = D10["dec"]
    out = {k: pd.Series(np.nan, index=C.index) for k in ("SMB", "MOM", "STR")}
    me = list(dec.index)
    for a, b in zip(me, me[1:] + [C.index[-1] + pd.Timedelta(days=1)]):
        cols = dec.loc[a].dropna().index
        days = R.index[(R.index > a) & (R.index <= b)]
        rr = R.loc[days, cols].clip(-0.95, 3.0)
        ia = C.index.get_loc(a)
        sigs = {"SMB": -mc.loc[a].reindex(cols), "MOM": C.iloc[ia - 21][cols] / C.iloc[ia - 252][cols] - 1,
                "STR": -(C.iloc[ia][cols] / C.iloc[ia - 21][cols] - 1)}
        for k, s in sigs.items():
            s = s.dropna()
            hi, lo = s[s >= s.quantile(2 / 3)].index, s[s <= s.quantile(1 / 3)].index
            out[k].loc[days] = bh_ew(rr[hi]) - bh_ew(rr[lo])
    f = pd.DataFrame(out)
    f["RF"] = mk["rf"]
    f["Mkt-RF"] = mk["bench"] - mk["rf"]
    f = f.dropna()
    pd.to_pickle(f, fn)
    return f


# ------------------------------------------------------------------ 사건 → 진입일·사건 연구
def attach_entry(ev, C, lag=1, first=None, ipo_days=365):
    """신호일 = 접수일(장 마감 뒤 접수도 있으므로 그날 종가에는 못 산다고 봄) → 진입 = 접수일 다음 거래일(lag=1) 시가.
    상장 1년 안(상장 직후 최대주주·기관 보고) 사건은 ipo 표시."""
    idx = C.index
    pos = idx.searchsorted(ev["date"].values, side="right") - 1 + lag   # 접수일이 거래일이면 그 위치 + lag
    ev = ev.copy()
    ev["i"] = pos
    ev = ev[(ev["i"] < len(idx)) & ev["code"].isin(C.columns)]
    ev["entry"] = idx[ev["i"].values]
    if first is not None:
        f = pd.to_datetime(first.reindex(ev["code"]).values)
        ev["ipo"] = (ev["date"].values - f) < np.timedelta64(ipo_days, "D")
    return ev.reset_index(drop=True)


def bhar(ev, C, O, bench_ret, hs=(1, 5, 20, 60, 120, 250), pre=60, dec_map=None, entry_open=True):
    """사건별 보유 후 수익(BHAR, 종목 − 벤치마크). 진입 = entry 날 시가(entry_open) 또는 종가.
    bench_ret: 날짜 일간수익 Series 또는 DataFrame(분위별, dec_map 으로 사건 분위 선택).
    상장폐지 등으로 가격이 끊기면 그 뒤 종목 수익 0(마지막 가격으로 현금화)."""
    Cv = C.values
    Ov = O.values
    col = {c: j for j, c in enumerate(C.columns)}
    if isinstance(bench_ret, pd.DataFrame):
        Bv = bench_ret.fillna(0.0).values
    else:
        Bv = bench_ret.fillna(0.0).values[:, None]
    n = len(C.index)
    rows = []
    for k, e in ev.iterrows():
        j = col[e["code"]]
        i = int(e["i"])
        bj = 0 if Bv.shape[1] == 1 else int(dec_map[k]) - 1
        p = Cv[:, j]
        p0 = Ov[i, j] if entry_open else p[i]
        if not np.isfinite(p0) or p0 <= 0:
            p0 = p[i]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        rec = {"k": k}
        # 공시 전(접수일 기준 −pre ~ 접수일 종가)
        i0 = i - 1  # 접수일(또는 그 직전 거래일)
        if i0 - pre >= 0 and np.isfinite(p[i0 - pre]) and np.isfinite(p[i0]):
            br = np.prod(1 + Bv[i0 - pre + 1:i0 + 1, bj]) - 1
            rec["pre"] = p[i0] / p[i0 - pre] - 1 - br
        # 진입일 하루(시가→종가) 벤치 몫: 진입일 벤치 수익의 절반으로 근사하지 않고 진입일 전체를 벤치로 둔다(보수적)
        last = p0
        for h in hs:
            e_i = i + h - 1
            if e_i >= n:
                break
            seg = p[i:e_i + 1]
            ok = np.isfinite(seg)
            if not ok.any():
                break
            last = seg[ok][-1]
            sr = last / p0 - 1
            br = np.prod(1 + Bv[i:e_i + 1, bj]) - 1
            rec[f"r{h}"] = sr
            rec[f"ab{h}"] = sr - br
        rows.append(rec)
    r = pd.DataFrame(rows).set_index("k")
    return ev.join(r, how="inner")


def car_table(df, groups, hs=(1, 5, 20, 60, 120, 250)):
    """그룹별: 건수, 공시 전 60일 초과, 각 기간 평균 초과·t값·중앙값·플러스 비율"""
    out = []
    for g, m in groups.items():
        x = df[m]
        row = {"그룹": g, "건수": len(x)}
        if "pre" in x:
            row["공시전60일"] = x["pre"].mean()
        for h in hs:
            c = f"ab{h}"
            if c not in x or x[c].notna().sum() < 10:
                continue
            v = x[c].dropna().clip(-1, 5)
            row[f"+{h}일"] = v.mean()
            row[f"t{h}"] = v.mean() / (v.std() / np.sqrt(len(v))) if v.std() > 0 else np.nan
            if h in (60, 120, 250):
                row[f"중앙{h}"] = v.median()
                row[f"플러스{h}"] = (v > 0).mean()
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 사건 따라 사기 포트폴리오
def follow_port(ev, C, O, rf, hold=120, cost=COST_KR, entry_open=True, max_w=None, start=None):
    """사건마다 진입일 시가에 사서 hold 거래일 보유(마지막 날 종가에 팖). 매일 열린 자리 동일가중, 자리 없으면 무위험.
    비용: 진입일·청산일 수익에서 편도 cost. 반환: 일간수익 Series, 일별 보유 수 Series, 거래 수, 회전율(연)"""
    Cv = C.values
    Ov = O.values
    col = {c: j for j, c in enumerate(C.columns)}
    n = len(C.index)
    S = np.zeros(n)
    N = np.zeros(n)
    trades = 0
    for _, e in ev.iterrows():
        j = col[e["code"]]
        i = int(e["i"])
        p = Cv[:, j]
        p0 = Ov[i, j] if entry_open else p[i - 1] if i > 0 else np.nan
        if not np.isfinite(p0) or p0 <= 0:
            p0 = p[i]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        end = min(i + hold, n)
        seg = pd.Series(p[i:end]).ffill().values
        if not np.isfinite(seg[0]):
            continue
        prev = np.concatenate([[p0], seg[:-1]])
        rr = seg / prev - 1
        rr = np.clip(np.nan_to_num(rr), -0.95, 3.0)
        rr[0] -= cost
        if end - i == hold:
            rr[-1] -= cost
        S[i:end] += rr
        N[i:end] += 1
        trades += 1
    idx = C.index
    port = pd.Series(np.where(N > 0, S / np.maximum(N, 1), rf.reindex(idx).fillna(0).values), index=idx)
    cnt = pd.Series(N, index=idx)
    if start is not None:
        port, cnt = port[start:], cnt[start:]
    yrs = len(port) / 252
    turn = trades * 2 / max(cnt[cnt > 0].mean(), 1) / yrs if trades else 0.0  # 연간 (매수+매도) / 평균 보유 수
    return port, cnt, trades, turn


def metrics(r, rf, bench=None):
    r = r.dropna()
    if len(r) < 60:
        return {}
    rfx = rf.reindex(r.index).fillna(0)
    yrs = len(r) / 252
    nav = (1 + r).cumprod()
    out = {"CAGR": nav.iloc[-1] ** (1 / yrs) - 1, "변동성": r.std() * np.sqrt(252),
           "샤프": (r - rfx).mean() / r.std() * np.sqrt(252), "MDD": (nav / nav.cummax() - 1).min()}
    if bench is not None:
        b = bench.reindex(r.index).fillna(0)
        out["벤치CAGR"] = (1 + b).prod() ** (1 / yrs) - 1
        out["초과CAGR"] = out["CAGR"] - out["벤치CAGR"]
        yr = (1 + r).groupby(r.index.year).prod() - (1 + b).groupby(b.index.year).prod()
        out["이긴 해"] = f"{int((yr > 0).sum())}/{len(yr)}"
    return out


def alpha(r, fac, cols):
    d = pd.concat([r.rename("r"), fac], axis=1, join="inner").dropna()
    if len(d) < 120:
        return {}
    y = d["r"] - d["RF"]
    out = {}
    for nm, cc in [("CAPM", ["Mkt-RF"]), ("요인", cols)]:
        m = sm.OLS(y, sm.add_constant(d[cc])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        out[f"{nm}알파"] = m.params["const"] * 252
        out[f"{nm}t"] = m.tvalues["const"]
        if nm == "요인":
            for c in cc:
                out[f"β{c}"] = m.params[c]
                out[f"t{c}"] = m.tvalues[c]
    return out


def fmt(m):
    o = []
    for k in ["CAGR", "벤치CAGR", "초과CAGR", "MDD", "샤프", "변동성", "회전율", "거래 수", "평균보유", "이긴 해", "CAPM알파", "CAPMt", "요인알파", "요인t"]:
        v = m.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if isinstance(v, str):
            o.append(f"{k} {v}")
        elif k in ("샤프", "CAPMt", "요인t"):
            o.append(f"{k} {v:+.2f}")
        elif k in ("거래 수",):
            o.append(f"{k} {int(v)}")
        elif k == "평균보유":
            o.append(f"{k} {v:.0f}")
        elif k == "회전율":
            o.append(f"{k} {v:.1f}배")
        else:
            o.append(f"{k} {v:+.1%}")
    return " | ".join(o)


def yearly(d):
    return pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in d.items()})


# ------------------------------------------------------------------ 미국 13D/13G
def sec_raw():
    rows = []
    for fn in sorted(glob.glob(str(CACHE / "sec" / "*.txt.gz"))):
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for ln in f:
                p = ln.rstrip("\n").split("|")
                if len(p) == 5:
                    rows.append(p)
    d = pd.DataFrame(rows, columns=["cik", "name", "form", "date", "file"])
    d["cik"] = d["cik"].astype(int)
    d["date"] = pd.to_datetime(d["date"])
    d["acc"] = d["file"].str.extract(r"(\d{10}-\d{2}-\d{6})")[0]
    d["kind"] = np.where(d["form"].str.contains("13D"), "13D", "13G")
    return d


def us_events(tickers_ok):
    d = sec_raw()
    tk = json.loads((CACHE / "sec" / "company_tickers.json").read_text(encoding="utf-8"))
    cmap = {}
    for v in tk.values():
        cmap.setdefault(int(v["cik_str"]), v["ticker"].replace(".", "-"))
    d["tic"] = d["cik"].map(cmap)
    d["has"] = d["tic"].isin(tickers_ok)
    g = d.groupby("acc")
    subj = d[d["has"]].groupby("acc").agg(tic=("tic", "first"), ntic=("tic", "nunique"), date=("date", "first"),
                                            kind=("kind", "first"))
    subj = subj[subj["ntic"] == 1]
    filers = d[~d["has"]].groupby("acc")["name"].apply(lambda s: " / ".join(sorted(set(s))))
    subj["filer"] = filers.reindex(subj.index).fillna("")
    subj = subj.reset_index()
    subj = subj.sort_values("date").drop_duplicates(["tic", "kind", "date"])
    return subj[subj["date"] >= "2015-01-01"].reset_index(drop=True), d


# ------------------------------------------------------------------ 사건 시점 코호트 벤치마크(재정렬 없음)
def kr_cohorts(mk, D10, horizon=300):
    """월말 a 마다 분위 k(1~10)와 전체(0) 종목을 동일 금액으로 사서 horizon 거래일 그대로 보유한 가치 경로.
    반환 dict[(a, k)] -> np.array(가치, a 다음 날부터), 상장폐지 뒤 현금. 사건 BHAR 의 벤치마크로 씀."""
    fn = WORK / "kr_cohort.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    R = mk["R"]
    dec = D10["dec"]
    out = {}
    idx = R.index
    for a in dec.index:
        ia = idx.get_loc(a)
        days = idx[ia + 1: ia + 1 + horizon]
        q = dec.loc[a].dropna()
        g = (1 + R.loc[days, q.index].clip(-0.95, 3.0).fillna(0.0)).cumprod()
        out[(a, 0)] = g.mean(axis=1).values
        for k in range(1, 11):
            out[(a, k)] = g[q.index[q == k]].mean(axis=1).values
    pd.to_pickle(out, fn)
    return out


def bhar_cohort(ev, mk, D10, coh, hs=(1, 5, 20, 60, 120, 250), entry_open=True, pre=60):
    """사건 BHAR: 종목(진입일 시가→h일째 종가, 일간 수익 누적·상장폐지 뒤 현금) − 같은 규모 분위 코호트(직전 월말 구성, 같은 기간 그대로 보유).
    ab = 분위 코호트 대비, abm = 전체 코호트 대비. 사건 분위 dec 열도 붙임."""
    C, O, R = mk["C"], mk["O"], mk["R"]
    Rv = R.clip(-0.95, 3.0).values
    Cv, Ov = C.values, O.values
    col = {c: j for j, c in enumerate(C.columns)}
    idx = C.index
    me = D10["dec"].index
    rows = []
    for k, e in ev.iterrows():
        j = col[e["code"]]
        i = int(e["i"])
        am = me[me < idx[i - 1]] if i > 0 else []
        if len(am) == 0:
            continue
        a = am[-1]
        dq = D10["dec"].loc[a].get(e["code"], np.nan)
        if not np.isfinite(dq):
            continue
        dq = int(dq)
        ia = idx.get_loc(a)
        off = i - (ia + 1)          # 코호트 경로에서 진입일 위치
        vk, v0 = coh[(a, dq)], coh[(a, 0)]
        p0 = Ov[i, j] if entry_open else Cv[i, j]
        if not (np.isfinite(p0) and p0 > 0 and np.isfinite(Cv[i, j])):
            continue
        rec = {"k": k, "dec": dq}
        if i - 1 - pre >= 0 and np.isfinite(Cv[i - 1 - pre, j]) and np.isfinite(Cv[i - 1, j]):
            rec["pre"] = Cv[i - 1, j] / Cv[i - 1 - pre, j] - 1
        g_first = Cv[i, j] / p0          # 진입일 시가→종가
        base_k = vk[off - 1] if off >= 1 else 1.0
        base_0 = v0[off - 1] if off >= 1 else 1.0
        # 벤치 진입일 몫: 진입일 하루 전체(전날 종가→종가) — 종목은 시가→종가라 벤치가 약간 불리하지 않게 보수적
        for h in hs:
            e_i = i + h - 1
            if e_i >= len(idx) or off + h - 1 >= len(vk):
                break
            rr = np.nan_to_num(Rv[i + 1:e_i + 1, j])
            sr = g_first * np.prod(1 + rr) - 1
            bk = vk[off + h - 1] / base_k - 1
            b0 = v0[off + h - 1] / base_0 - 1
            rec[f"r{h}"] = sr
            rec[f"ab{h}"] = sr - bk
            rec[f"abm{h}"] = sr - b0
        rows.append(rec)
    r = pd.DataFrame(rows).set_index("k")
    return ev.join(r, how="inner")
