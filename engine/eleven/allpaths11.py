"""Apply the independent settlement, inventory and margin recheck to every registered path."""
from audit11 import *
from accounts11 import FAMILY
import gc

def run(name):
    rows=[]
    def record_path(label,period,scenario,request):
        r=e.run(name,period,scenario,trace=True,attr=False,request=request)
        try:
            stats=reconcile(e.m,h,r,scenario)
        except Exception as exc:
            raise RuntimeError((name,label,period,scenario)) from exc
        rows.append(dict(name=name,period=label,test=scenario,days=len(r.y),
                         final=r.series('nav')[-1],**stats))
    for period in STAGES:
        request=e.prepare(CASES_BY_ID[name],e.m.span(period)[0])
        for test in (TESTS if period in ('whole','late') and name in FAMILY else ['base']):
            record_path(period,period,test,request)
    if name in FAMILY:
        for a,b in e.m.restart():
            request=e.prepare(CASES_BY_ID[name],a)
            record_path(ymd(e.m.date[a]),(a,b),'base',request)
            rows[-1]['test']='restart'
    return rows

def compare(a):
    ref=read(OUT/'accounts.csv.gz')
    restart=read(OUT/'restarts.csv.gz')
    rt=restart.rename(columns={'start':'period'}).assign(test='restart')
    key=['name','period','test']
    columns=key+['days','final','trades','forced']
    both=pd.concat([ref[columns],rt[columns]],ignore_index=True)
    also=a.merge(both,on=key,validate='one_to_one')
    assert len(also)==len(both)==len(a)==8382
    close(also.days_x,also.days_y)
    close(also.final_x,also.final_y)
    close(also.fills,also.trades+also.forced)
    out=a[a.period.isin(['whole','late'])&(a.test=='base')].drop(columns=['test','days','final'])
    put('audit.csv',out)
    put('audit_all.csv.gz',a)
    print(a[['fills','hours','settlements','gap','mismatch']].sum())
    print(a.filter(regex='err').max())
def main():
    global h,e
    e=load_engine()
    m=e.m;h=Hours(m)
    v=m.pay
    h.funding=np.zeros_like(h.px)
    h.settle=np.zeros_like(h.px)
    h.est=np.zeros_like(h.px,dtype=bool)
    h.receipt=np.zeros_like(h.px)
    h.funding[v.row,v.hour]=v.rate*v.settle
    h.settle[v.row,v.hour]=v.settle
    h.est[v.row,v.hour]=v.estimate!=0
    h.receipt[v.row,v.hour]=v.settle*.001*(v.interval/8.)
    gc.collect()
    rows=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
        for i,x in enumerate(workers.map(run,list(CASES_BY_ID))):
            rows.extend(x)
            if i%5==0:print('checked',i+1,len(rows),flush=True)
    data=pd.DataFrame(rows)
    put('audited.csv.gz',data,CACHE)
    compare(data)
if __name__=='__main__':main()
