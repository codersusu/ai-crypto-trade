"""Reconcile live-size targets with actual hourly cash and USD-M turnover, offline by default.

The account uses the shared C++ trade engine. In hourly mode the extension below
books 01:00 and 02:00 UTC funding to the pre-sale and intermediate portfolios.
This script only reads public-market snapshots, never an exchange account.
"""
from pathlib import Path
import sys,os,gzip,hashlib,json,inspect,subprocess,tempfile,ctypes as ct,argparse
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--root',type=Path,default=HERE.parents[1])
ap.add_argument('--collect',action='store_true',help='Only when assembling a new public snapshot')
ap.add_argument('--prior',type=Path,help='Optional prior archive of USD-M monthly responses for --collect')
ap.add_argument('--v5-only',action='store_true')
ap.add_argument('--audit-dir',type=Path,help='Directory that provides the unit mapping module')
args=ap.parse_args()
sys.path.insert(0,str(args.root/'engine'))
from manager import Exchange,Universe,common,spot_model,signals,alloc,combine,specs,replace,np,pd,WINDOWS
import core
from collect import CACHE,collect,location,endpoints
INPUT=HERE/'inputs'
RESULTS=HERE/'results'
MONTH='requests.tsv'
CAPS=(100,1000,10000)
# name: use current or lag-constrained turnover, participation cap, decision lag, trading friction
MODES={'h10':(False,.001,2,1.),'h1':(False,.0001,2,1.),
       'prior10':(True,.001,2,1.),'prior1':(True,.0001,2,1.),'stress':(True,.0001,3,2.),
       'earliest':(False,.0001,2,1.),'halfFund':(True,.0001,2,1.),
       'delay':(True,.0001,3,1.),'double':(True,.0001,2,2.)}

def plans(m):
    d=common(m)
    sp,market=spot_model(m)
    u=Universe(m,d,'top36')
    a=alloc(signals(m,u,market))[0]
    def dynamic(pl):return combine(m,[pl]+sp,a['broadOnly'])
    p=specs()
    base=u.plan(p['baseline']);wide=u.plan(replace(p['winner'],limit=.14))
    out=dict(baseline=base,baseline_dynamic=dynamic(base),winner_dynamic=dynamic(u.plan(p['winner'])),
             spotMix_long=wide,wide_dynamic=dynamic(wide))
    if not args.v5_only:
        from round6 import hourly_plans,target_plans
        extra=hourly_plans(m,d,sp,market)
        follow=target_plans(m,d,sp,market,extended=True)
        for k in ('flow_fast','mix_fast'):extra[k]=follow[k]
        assert not set(out).intersection(extra)
        out.update(extra)
        # Ex-post unit mapping diagnostic. Do not rank it with the original strategies.
        sys.path.insert(0,str(args.audit_dir or args.root/'research'/'audit6'))
        old=sys.argv
        try:
            sys.argv=[old[0],str(args.root)]
            from mapping import aliases
        finally:
            sys.argv=old
        mapped=target_plans(m,aliases(m,d)[0],sp,market,extended=True)
        for k in ('mix10_ref','mix_ref','mix_cap','mix_spread','mix_fast'):
            out['units_'+k]=mapped[k]
    return out

def hourly_kernel():
    """Private, checked extension of the shared kernel. No checkout modification."""
    code=(core.ROOT/'sim.cpp').read_text()
    def inject(key,new):
        nonlocal code
        if code.count(key)!=1:raise RuntimeError('Simulator version mismatch: '+key)
        code=code.replace(key,new)
    # First 4 tape planes are the standard [VWAP,volume] pairs. The next 2 are funding.
    # Last two record eligible order events. A negative VWAP requests another month.
    inject('int tloc=((reduce?0:2)*T+i)*N+j;', '''int tloc=((reduce?0:2)*T+i)*N+j;
      tape[((reduce?6:7)*T+i)*N+j]=fabs(units);''')
    inject('record(j,units,deal,fee,active?1:3);','''record(j,units,deal,fee,active?1:3);
    if(tape && n<=capacity)orders[(n-1)*10+9]=reduce?1:2;''')
    inject('auto fill=[&]', '''auto settle=[&](int hour){
    for(int j:todo){
      double f=-q[j]*tape[((3+hour)*T+i)*N+j];
      cash+=f;equity+=f;day[5]+=f;
    }
  };
  if(tape)settle(1);
  auto fill=[&]''')
    inject('double sum=0;','''if(tape)settle(2);
   double sum=0;''')
    with tempfile.TemporaryDirectory() as tmp:
        so=str(Path(tmp)/'hours.so')
        subprocess.run(['g++','-std=c++17','-x','c++','-shared','-fPIC','-O3','-','-o',so],input=code.encode(),check=True)
        s=ct.CDLL(so).sim
        s.argtypes=core.engine.argtypes;s.restype=core.engine.restype
    return s

def split_funding(m):
    # Sunken mark fallback matches the daily model; no missing marks in these two hours.
    pieces=[]
    for j,d in enumerate(['data','extra','third','fourth','fresh']):
        a=pd.read_csv(core.IN/d/'fundingRate.csv.gz',keep_default_na=False,na_values=[''])
        if j:a=a[~a.symbol.isin(['BTC','ETH'])]
        a=a[(a.time>=pd.Timestamp(WINDOWS['late'][0]).value//1000000)&
            (((a.time//3600000)%24).isin([1,2]))].copy()
        a['hour']=(a.time//3600000)%24
        a['date']=pd.to_datetime(a.time//86400000,unit='D')
        a['pay']=a.rate*a.mark
        pieces.append(a)
    both=pd.concat(pieces);assert both.mark.gt(0).all() and (both.time%3600000<60000).all()
    return [both[both.hour==h].pivot(index='date',columns='symbol',values='pay').reindex_like(m.fc).fillna(0.).to_numpy() for h in [1,2]]

def archive(m,pairs,refresh):
    if refresh:
        def gen():
            for pair in sorted(pairs):
                x=json.load(gzip.open(location(pair)))
                assert x['url']==endpoints(pair)
                yield x
        data=list(gen())
        INPUT.mkdir(exist_ok=True)
        (HERE/MONTH).write_text(''.join(f'{s}\t{d}\n' for s,d in sorted(pairs)))
        with gzip.GzipFile(str(INPUT/'hours.json.gz'),'wb',mtime=0) as f:
            f.write(json.dumps(data,separators=(',',':'),ensure_ascii=False).encode())
    else:data=json.load(gzip.open(INPUT/'hours.json.gz'))
    got={(x['symbol'],x['month']) for x in data}
    assert got==pairs and len(got)==len(data)
    tape=np.full((8,m.t,m.n),-1.,dtype='d');tape[4:]=0.
    vol0=np.full((m.t,m.n),-1.,dtype='d')
    px0=vol0.copy()
    col={s:j for j,s in enumerate(m.symbol)};epoch=int(m.idx[0].value//86400000000000)
    daym=m.idx.strftime('%Y-%m').to_numpy()
    sources=[]
    for rec in data:
        sym=rec['symbol'];mon=rec['month'];j=col[sym]
        assert rec['url']==endpoints((sym,mon))
        seen=set(); n0=0;missing=0
        for t,v,q,o,c in rec['bars']:
            h=(t//3600000)%24;i=t//86400000-epoch
            assert h in (0,1,2) and t%3600000==0 and daym[i]==mon and t not in seen
            seen.add(t)
            v,q,o=map(float,(v,q,o))
            assert v>=0 and q>=0
            if h==0:
                if m.buf[0,i,j]>0:
                    assert abs(o-m.buf[0,i,j])<1.e-7,(sym,mon,i,o,m.buf[0,i,j])
                    n0+=1
                vol0[i,j]=v
                px0[i,j]=q/v if v>0 else 0.
            else:
                index=2*(h-1);tape[index,i,j]=q/v if v>0 else 0.
                tape[index+1,i,j]=v
                if v<=0:missing+=1
        sources.append(dict(symbol=sym,month=mon,url=rec['url'],sha256=rec['hash'],rows=len(seen),checked=n0,zero_volume=missing))
    return tape,vol0,px0,pd.DataFrame(sources)

def set_prices(tape,vol0,px0,mode):
    # 01 and 02 (ordinary), or 00 and 01 (earliest), always in UTC.
    if mode=='earliest':
        tape[2],tape[3]=tape[0],tape[1]
        tape[0],tape[1]=px0,vol0
    elif MODES[mode][0]:
        np.minimum(tape[3],tape[1],out=tape[3])
        np.minimum(tape[1],vol0,out=tape[1])

def set_funding(m,tape,mode,late,midnight):
    factor=.5 if mode=='halfFund' else 1.
    m.buf[5]=midnight*factor
    if mode=='earliest':
        tape[4,:,m.s:]=0.
        tape[5,:,m.s:]=m.hourly[0]
    else:
        tape[4,:,m.s:]=m.hourly[0]*factor
        tape[5,:,m.s:]=m.hourly[1]*factor
    m.buf[6]=late*factor-tape[4]-tape[5]

def simulate(m,plans0,tape,vol0,px0,late):
    orig=core.engine
    second=hourly_kernel()
    days=m.idx.strftime('%Y-%m').to_numpy()
    base=tape[:4].copy()
    req=set()
    midnight=m.buf[5].copy()
    first=m.idx.get_loc(WINDOWS["late"][0])
    rows=[];records=[]
    for n,plan in plans0.items():
        for cap in CAPS:
            daily=m.run(plan,1,WINDOWS['late'],cap=cap)
            rows.append(dict(name=n,mode='open',cap=cap,**daily))
    core.engine=second
    try:
        for mode,(prev,part,lag,mult) in MODES.items():
            tape[:4]=base
            set_prices(tape,vol0,px0,mode)
            set_funding(m,tape,mode,late,midnight)
            for n,plan in plans0.items():
                for cap in CAPS:
                    tape[6:,first:]=0.
                    z,y,j=m.run(plan,1,WINDOWS['late'],cap=cap,lag=lag,mult=mult,
                        detail=True,tape=tape,participation=part)
                    # Reject any unknown prices, even on requests that ultimately would not fill.
                    stats=dict(name=n,mode=mode,cap=cap,**z)
                    fields=[]
                    for tick in range(2):
                        i,k=np.nonzero(tape[6+tick,first:]);i+=first
                        v=tape[2*tick,i,k];available=tape[2*tick+1,i,k]
                        good=(v>=0)&(available>=0)
                        if not good.all():req.update(zip((m.symbol[jj] for jj in k[~good]),days[i[~good]]))
                        fields.append((len(i),int((available==0).sum()),int((tape[6+tick,i,k]>part*available+1.e-8).sum())))
                    stats.update(zip(['attempts','zero','clipped'],np.sum(fields,axis=0)))
                    rows.append(stats)
                    records.append((stats,y,j))
    finally:
        m.buf[5]=midnight;m.buf[6]=late;core.engine=orig
        tape[:4]=base
    return pd.DataFrame(rows),records,req

def go():
    m=Exchange('union')
    pl=plans(m)
    print('targets',list(pl),flush=True)
    m.hourly=split_funding(m)
    late=m.buf[6].copy()
    pairs={tuple(v.split('\t')) for v in (HERE/MONTH).read_text().splitlines() if v}
    if args.collect and collect(pairs,args.prior).get('error'):raise RuntimeError('incomplete initial snapshot')
    for it in range(12):
        tape,vol0,px0,sources=archive(m,pairs,args.collect)
        tab,outputs,needed=simulate(m,pl,tape,vol0,px0,late)
        print('iteration',it,'missing',len(needed),'have',len(pairs),flush=True)
        if not needed:break
        gaps=needed&pairs
        if gaps:raise RuntimeError(('incomplete observed hours',sorted(gaps)))
        if not args.collect:raise RuntimeError('incomplete snapshot')
        if collect(needed,args.prior).get('error'):raise RuntimeError('hour query failed')
        pairs|=needed
    else:raise RuntimeError('hours incomplete')
    assert not (tape[[0,2]]==-2.).any()
    print(tab.pivot(index=['name','cap'],columns='mode',values='cagr').round(4).to_string(),flush=True)
    from reconcile import reconcile
    reconcile(m,tab,outputs,tape,vol0,px0,MODES,HERE)
    tab.to_csv(HERE/'summary.csv',index=False)
    sources.to_csv(HERE/'sources.csv',index=False)

if __name__=='__main__':go()
