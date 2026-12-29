"""Build the standalone, self-contained round report from published results only."""
from plan12 import *


def clean(x):
    if pd.isna(x):return None
    if isinstance(x,str):return x
    if isinstance(x,(bool,np.bool_)):return bool(x)
    if not np.isfinite(x):return None
    if x==int(x):return int(x)
    return round(float(x),6)


def data():
    x=read(DEST/'accounts.csv.gz',low_memory=False)
    x=x[x.capital==CAP]
    a=x[x.test!='restart'].set_index(['name','period','test'])
    monthly=x[x.test=='restart'].pivot(index='period',columns='name',values='cagr').sort_index()
    d=read(DEST/'decision.csv').set_index('name')
    nav=read(DEST/'nav.csv.gz')
    out=dict(dates={},months=list(monthly.index),strategies={})
    # One point per seven days and the last day. All table statistics use daily balances.
    lines={}
    for p in ('whole','late'):
        y=nav[nav.period==p].pivot(index='day',columns='name',values='nav').sort_index()
        start,end=pd.Timestamp(STAGES[p][0]),pd.Timestamp(STAGES[p][1])
        dates=pd.date_range(start,end,freq='D')
        assert len(y)==len(dates)
        picked=sorted(set([*range(6,len(dates),7),len(dates)-1]))
        out['dates'][p]=[ymd(start-pd.Timedelta(days=1))]+[ymd(dates[k]) for k in picked]
        lines[p]=y.iloc[picked]
    for name,c in CASES.items():
        row=d.loc[name]
        obj=dict(book=c.book,rule=c.rule,k=c.ceiling,months=[clean(v) for v in monthly[name]],
                 median=clean(row.monthly_median),minimum=clean(row.monthly_low),
                 dd_month=clean(row.monthly_maxdd),count=clean(row.monthly_over50),
                 flags=clean(row.monthly_margin_flags),stops=clean(row.monthly_stopped),
                 pass35=bool(row.pass35),pass50=bool(row.pass50))
        for p in ('whole','late'):
            b=a.loc[name,p,'base']
            q={k:clean(b[k]) for k in ('cagr','dd','intraday','peak_gross','final','hourdd','hours_over',
              'partial','breach10','shock','pair','all_short','outsize','joint100','long50','slack','jump',
              'ratio','turnover','incomplete_l','flat_l','incomplete_s','flat_s','cost','fund','days','stop_utc')}
            for test in ('none','joint','thin','cashstress','latest'):
                q[test]=clean(a.loc[(name,p,test),'cagr'])
            q['nav']=[1000]+[None if pd.isna(z) else round(float(z),2) for z in lines[p][name]]
            if not b.failed:assert q['nav'][-1]==round(b.final,2)
            else:assert q['nav'][-1] is None
            obj[p]=q
        out['strategies'][name]=obj
    return json.dumps(out,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')


def build():
    template=Path(__file__).with_name('compare.html.in').read_text()
    assert template.count('@@CONTENT@@')==1
    return template.replace('@@CONTENT@@',data())


if __name__=='__main__':
    output=DEST/'compare.html'
    result=build()
    if '--verify' in sys.argv:assert output.read_text()==result
    else:output.write_text(result)
    print('Standalone report',len(result.encode()),'bytes')
