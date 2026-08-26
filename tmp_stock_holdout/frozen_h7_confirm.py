import json, math, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

COST=0.00585
SEED=20260826
MA20_BOTTOM20=-0.0530062248760699
HV_MKT_ATR=0.035289016939021686
RULE='HV_MA20_BOTTOM20__AVG_VALUE20_HIGH__TOP1__H7'
Y='https://query1.finance.yahoo.com/v8/finance/chart'
MANIFEST='https://raw.githubusercontent.com/voidful/tw_stocker/main/data/manifest.json'
UA={'User-Agent':'Mozilla/5.0'}

S=requests.Session(); S.headers.update(UA)

def get_json(url, params=None, tries=4):
    err=None
    for i in range(tries):
        try:
            r=S.get(url,params=params,timeout=30)
            r.raise_for_status(); return r.json()
        except Exception as e:
            err=e; time.sleep(1.5*(i+1))
    raise RuntimeError(f'GET failed {url} {params}: {err}')

def yahoo(symbol, interval, range_):
    try:
        j=get_json(f'{Y}/{symbol}',{'range':range_,'interval':interval,'events':'div,splits'})
        if j.get('chart',{}).get('error') or not j.get('chart',{}).get('result'): return pd.DataFrame()
        r=j['chart']['result'][0]; ts=r.get('timestamp') or []; q=(r.get('indicators',{}).get('quote') or [{}])[0]
        if not ts: return pd.DataFrame()
        z=pd.DataFrame({'ts':pd.to_datetime(ts,unit='s',utc=True),
                        'Open':q.get('open'),'High':q.get('high'),'Low':q.get('low'),'Close':q.get('close'),'Volume':q.get('volume')})
        z['ts']=z.ts.dt.tz_convert('Asia/Taipei')
        for c in ['Open','High','Low','Close','Volume']: z[c]=pd.to_numeric(z[c],errors='coerce')
        return z[z.Close.gt(0)].dropna(subset=['Close']).sort_values('ts').drop_duplicates('ts')
    except Exception:
        return pd.DataFrame()

def get_symbol(code):
    for suf in ['.TW','.TWO']:
        s=code+suf
        d=yahoo(s,'1d','1y')
        if len(d)>=30: return s,d
    return None,pd.DataFrame()

def prep_daily(d):
    a=d.copy(); a['date']=a.ts.dt.date
    a=a.groupby('date').agg(open=('Open','first'),high=('High','max'),low=('Low','min'),close=('Close','last'),volume=('Volume','sum')).reset_index()
    pc=a.close.shift(); tr=np.maximum(a.high-a.low,np.maximum((a.high-pc).abs(),(a.low-pc).abs()))
    a['atr14']=tr.rolling(14,min_periods=10).mean().shift()
    for n in [20,60,99]: a[f'ma{n}']=a.close.rolling(n,min_periods=max(10,n//2)).mean().shift()
    for n in [5,10,20,60]:
        a[f'high{n}']=a.high.rolling(n,min_periods=max(3,n//2)).max().shift()
        a[f'low{n}']=a.low.rolling(n,min_periods=max(3,n//2)).min().shift()
    a['avg_value20']=(a.close*a.volume).rolling(20,min_periods=10).mean().shift()
    return a.set_index('date')

def prep_5m(d):
    z=d.copy(); z['date']=z.ts.dt.date; z['hm']=z.ts.dt.strftime('%H:%M'); return z

def num(x):
    try:
        v=float(x); return v if math.isfinite(v) else np.nan
    except Exception: return np.nan

def levels(px,r,early_low,vwap):
    su=[]; re=[]
    for k in ['ma20','ma60','ma99','low5','low10','low20']:
        v=num(r.get(k));
        if v>0 and v<=px: su.append((v,k))
    for v,k in [(early_low,'early_low'),(vwap,'vwap')]:
        if num(v)>0 and v<=px: su.append((v,k))
    for k in ['high5','high10','high20','high60']:
        v=num(r.get(k));
        if v>px: re.append((v,k))
    return (max(su) if su else (np.nan,'none')),(min(re) if re else (np.nan,'none'))

def bench_frame():
    sym,dd=get_symbol('0050'); m5=yahoo(sym,'5m','60d'); z=prep_5m(m5); dt=prep_daily(dd)
    by={d:g for d,g in z.groupby('date',sort=False)}; cal=sorted(by)
    bm={}; entries={}
    for i,d in enumerate(cal):
        f=by[d][(by[d].hm>='09:00')&(by[d].hm<='09:30')]
        g35=by[d][by[d].hm>='09:35']
        if len(f)>=4 and d in dt.index and i>0 and cal[i-1] in dt.index:
            prev=num(dt.loc[cal[i-1]].close)
            if prev>0: bm[str(d)]=num(f.iloc[-1].Close)/prev-1
        if not g35.empty: entries[d]=num(g35.iloc[0].Open)
    return sym,dt,z,cal,bm,entries

BSYM,BD,B5,CAL,BM,BENTRY=bench_frame()
CALPOS={d:i for i,d in enumerate(CAL)}

def one(code):
    sym,dd=get_symbol(code)
    if not sym: return [],{'code':code,'status':'no_symbol'}
    m5=yahoo(sym,'5m','60d');
    if m5.empty: return [],{'code':code,'status':'no_5m'}
    z=prep_5m(m5); dt=prep_daily(dd); by={d:g for d,g in z.groupby('date',sort=False)}; rows=[]
    for d,g in by.items():
        i=CALPOS.get(d)
        if i is None or i==0 or d not in dt.index or CAL[i-1] not in dt.index: continue
        f=g[(g.hm>='09:00')&(g.hm<='09:30')]
        g35=g[g.hm>='09:35']
        if len(f)<4 or g35.empty: continue
        r=dt.loc[d]; pr=dt.loc[CAL[i-1]]
        px=num(f.iloc[-1].Close); atr=num(r.atr14); vol=f.Volume.fillna(0).clip(lower=0); typ=(f.High+f.Low+f.Close)/3
        if not (np.isfinite(px) and np.isfinite(atr) and atr>0): continue
        vwap=float((typ*vol).sum()/vol.sum()) if vol.sum()>0 else float(f.Close.mean())
        el,eh=num(f.Low.min()),num(f.High.max()); (sup,st),(res,rt)=levels(px,r,el,vwap)
        if not(np.isfinite(sup) and np.isfinite(res)): continue
        prev=num(pr.close); ret=px/prev-1 if prev>0 else np.nan; bench=BM.get(str(d),np.nan)
        pv=num(pr.volume); pace=(float(vol.sum())/pv)/(30/270) if pv>0 else np.nan
        rp=(px-el)/(eh-el) if eh>el else np.nan; av=num(r.avg_value20); vd=px/vwap-1 if vwap>0 else np.nan; rel=ret-bench if np.isfinite(bench) else np.nan
        if not(px>=10 and av>=5e7 and -0.04<=ret<=0.03 and -0.025<=vd<=0.015 and rp<=0.80 and rel>=-0.025 and pace>=0.25): continue
        ma20=num(r.ma20); dist=px/ma20-1 if ma20>0 else np.nan
        rows.append({'date':str(d),'code':code,'symbol':sym,'feature_price_0930':px,'atr_pct0930':atr/px,'dist_ma20_0930':dist,
                     'avg_value20':av,'ret0930':ret,'relative_0050':rel,'volume_pace':pace,'vwap_diff':vd,'range_position':rp,
                     'entry_0935':num(g35.iloc[0].Open)})
    return rows,{'code':code,'status':'ok','rows':len(rows)}

manifest=get_json(MANIFEST)
codes=sorted({str(x.get('ticker')) for x in manifest.get('files',[]) if x.get('frequency')=='intraday' and str(x.get('ticker','')).isdigit() and len(str(x.get('ticker')))==4 and not str(x.get('ticker')).startswith('0')})
parts=[]; stats=[]
with ThreadPoolExecutor(max_workers=12) as ex:
    fs={ex.submit(one,c):c for c in codes}
    for fut in as_completed(fs):
        c=fs[fut]
        try:
            rr,ss=fut.result(); parts.extend(rr); stats.append(ss)
        except Exception as e: stats.append({'code':c,'status':'error','error':repr(e)})
base=pd.DataFrame(parts)
if base.empty: raise SystemExit('no fresh feature rows')
base['date_dt']=pd.to_datetime(base.date)
# Frozen high-vol definition: cross-sectional median ATR% among V4-invariant-filtered rows.
mk=base.groupby('date').agg(mkt_atr=('atr_pct0930','median'),candidate_rows=('code','size')).reset_index()
base=base.merge(mk[['date','mkt_atr']],on='date',how='left')
base['high_vol']=base.mkt_atr>=HV_MKT_ATR
base['oversold']=base.dist_ma20_0930<=MA20_BOTTOM20
elig=base[base.high_vol & base.oversold].sort_values(['date','avg_value20'],ascending=[True,False]).groupby('date').head(1).copy()
# Frozen 7-global-trading-day exit at first 09:35-or-later bar Open.
# We already downloaded candidate's 5m only transiently; refetch only selected symbols for outcome.
outcomes=[]
for _,r in elig.iterrows():
    d=pd.Timestamp(r.date).date(); i=CALPOS.get(d,-1)
    if i<0 or i+7>=len(CAL): continue
    xd=CAL[i+7]; m5=yahoo(r.symbol,'5m','60d'); z=prep_5m(m5); gx=z[(z.date==xd)&(z.hm>='09:35')]
    if gx.empty or not(r.entry_0935>0): continue
    exitpx=num(gx.iloc[0].Open); gross=exitpx/r.entry_0935-1; net=gross-COST
    if abs(gross)>0.60: continue
    outcomes.append({'signal_date':str(d),'exit_date':str(xd),'code':r.code,'entry_0935':float(r.entry_0935),'exit_0935_h7':exitpx,
                     'gross_return':gross,'net_return':net,'mkt_atr':float(r.mkt_atr),'dist_ma20_0930':float(r.dist_ma20_0930),'avg_value20':float(r.avg_value20)})
tr=pd.DataFrame(outcomes)

def metrics(x):
    if len(x)==0:return {'events':0,'net_ev':None,'PF':None,'win_rate':None,'bootstrap90':[None,None],'bootstrap95':[None,None]}
    a=x.net_return.to_numpy(float); neg=-a[a<0].sum(); pf=float(a[a>0].sum()/neg) if neg>0 else float('inf')
    rng=np.random.default_rng(SEED); bs=np.array([rng.choice(a,len(a),replace=True).mean() for _ in range(10000)]) if len(a)>1 else np.array([a[0]])
    return {'events':int(len(a)),'net_ev':float(a.mean()),'PF':pf,'win_rate':float((a>0).mean()),
            'bootstrap90':[float(np.quantile(bs,.05)),float(np.quantile(bs,.95))],
            'bootstrap95':[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))]}
met=metrics(tr)
quarters=[]; months=[]
if len(tr):
    tr['quarter']=pd.PeriodIndex(pd.to_datetime(tr.signal_date),freq='Q').astype(str); tr['month']=pd.to_datetime(tr.signal_date).dt.strftime('%Y-%m')
    quarters=tr.groupby('quarter').agg(events=('net_return','size'),net_ev=('net_return','mean')).reset_index().to_dict('records')
    months=tr.groupby('month').agg(events=('net_return','size'),net_ev=('net_return','mean')).reset_index().to_dict('records')
# independent episode clusters: consecutive signal events separated by <=7 global trading days are one cluster
clusters=[]
if len(tr):
    zz=tr.sort_values('signal_date').copy(); cid=0; prev=None
    vals=[]
    for _,r in zz.iterrows():
        cur=CALPOS.get(pd.Timestamp(r.signal_date).date())
        if prev is None or cur-prev>7: cid+=1
        vals.append(cid); prev=cur
    zz['cluster']=vals; cc=zz.groupby('cluster').agg(start=('signal_date','min'),end=('signal_date','max'),events=('net_return','size'),net_ev=('net_return','mean')).reset_index()
    clusters=cc.to_dict('records')
    ca=cc.net_ev.to_numpy(float)
    if len(ca)>1:
        rng=np.random.default_rng(SEED+1); cbs=np.array([rng.choice(ca,len(ca),replace=True).mean() for _ in range(10000)])
        cluster_boot90=[float(np.quantile(cbs,.05)),float(np.quantile(cbs,.95))]
    else: cluster_boot90=[None,None]
else: cluster_boot90=[None,None]
# Confirmation is intentionally strict; no tuning of thresholds, ranker, TopN or horizon is allowed here.
formal=bool(met['events']>=20 and met['net_ev'] is not None and met['net_ev']>0 and met['PF'] is not None and met['PF']>1 and met['bootstrap90'][0] is not None and met['bootstrap90'][0]>0 and len(clusters)>=5 and cluster_boot90[0] is not None and cluster_boot90[0]>0)
status='completed_confirmatory_pass' if formal else ('completed_rejected' if met['events']>=20 and (met['net_ev'] is None or met['net_ev']<=0 or met['PF']<=1) else 'completed_insufficient_or_not_robust')
res={'schema_version':1,'audit_version':'FROZEN_H7_FRESH_HOLDOUT_20260826','status':status,'formal_retained':formal,'probability_display_allowed':False,
     'frozen_rule':{'name':RULE,'ma20_bottom20_threshold':MA20_BOTTOM20,'high_vol_median_atr_threshold':HV_MKT_ATR,'rank':'avg_value20 descending','topN':1,'entry':'09:35 Open','holding_days_global':7,'exit':'09:35 Open on +7 global trading day','round_trip_cost':COST,'parameter_changes_on_fresh_data':False},
     'data':{'source':'Yahoo Finance chart API anonymous 5m range=60d + 1d range=1y for prior-day rolling indicators','benchmark_symbol':BSYM,'fresh_5m_calendar_start':str(min(CAL)) if CAL else None,'fresh_5m_calendar_end':str(max(CAL)) if CAL else None,'source_codes_attempted':len(codes),'feature_rows':int(len(base)),'feature_codes':int(base.code.nunique()),'feature_dates':int(base.date.nunique()),'high_vol_dates':int(mk[mk.mkt_atr>=HV_MKT_ATR].date.nunique()),'eligible_top1_dates_before_horizon':int(len(elig)),'evaluable_events_after_h7':int(len(tr)),'download_status_counts':pd.Series([x.get('status') for x in stats]).value_counts().to_dict()},
     'fresh_holdout_metrics':met,'quarters':quarters,'months':months,'independent_clusters':{'count':len(clusters),'bootstrap90_cluster_ev':cluster_boot90,'clusters':clusters},
     'gate':{'events_min':20,'net_ev_gt':0,'PF_gt':1,'event_bootstrap90_lower_gt':0,'independent_clusters_min':5,'cluster_bootstrap90_lower_gt':0},
     'interpretation':'This is a pristine confirmatory check of the frozen exploratory rule. If sample size or independent volatility episodes are insufficient, the rule remains research-only even when point EV is positive.'}
out=Path('tmp_stock_holdout/output'); out.mkdir(parents=True,exist_ok=True)
(out/'fresh_holdout_result.json').write_text(json.dumps(res,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
tr.to_csv(out/'fresh_holdout_trades.csv',index=False)
base[['date','code','atr_pct0930','dist_ma20_0930','avg_value20','mkt_atr','high_vol','oversold']].to_csv(out/'fresh_feature_audit.csv.gz',index=False,compression='gzip')
print(json.dumps(res,ensure_ascii=False,indent=2,default=str))
