"""One-account execution, with side-specific settlements, margin and tail-shock diagnostics.

The base C++ logic is reused verbatim except for the checked substitutions below.
All weights are strategy targets. Filled positions alone generate P&L.
"""
from book import *
from functools import lru_cache
EXTRA='maxshort maxpair room slack overload terminal earlymiss entry_clips'.split()
def exact_exit(cpp):
    """Keep the original inventory when it is already an exact multiple of the lot.
    Never bypass a cash-market minimum, participation cap, or partial fill.
    """
    a='if(reduce && fabs(units)>fabs(q[j]))units=-q[j];'
    b='units=copysign(floor(min(lmt,fabs(units))/lot+1.e-8)*lot,units);'
    assert cpp.count(a)==cpp.count(b)==1
    cpp=cpp.replace(a,'if(reduce && (fabs(units)>fabs(q[j]) || (desired[j]==0. && amount==fabs(budget))))units=-q[j];')
    return cpp.replace(b,'if(lmt<fabs(units))units=copysign(floor(lmt/lot+1.e-8)*lot,units);')
@lru_cache(maxsize=6)
def kernel(guard=False,fractional=False,legacy_close=False):
    cpp=(ROOT7/'engine/sim.cpp').read_text()
    def change(a,b):
        nonlocal cpp
        assert cpp.count(a)==1,a
        cpp=cpp.replace(a,b)
    change('px(5,j)','px(q[j]<0?7:5,j)')
    change('px(6,j)','px(q[j]<0?8:6,j)')
    change('double *day=out+(i-a)*17;','double *day=out+(i-a)*25;')
    cpp=cpp.replace('day[-17]','day[-25]')
    change('if(px(0,j)<=0){','if(px(0,j)<=0){day[22]++;')
    # Trade timing. A zero tape value means insufficient activity. A negative sentinel
    # records an unknown hour and blocks the fill. No open-price substitution.
    change('if(tape[tloc]<0){tape[tloc]=-2.;}', 'if(tape[tloc]<0){day[23]++;day[7]++;return;}')
    change('if(lmt<fabs(units))day[8]++;','if(lmt+1e-8<fabs(units)){day[8]++;day[24]++;}')
    change('auto fill=[&]', '''auto settle=[&](int hour){
       for(int j:todo){
         double f=-q[j]*tape[((3+hour)*T+i)*N+j];
         cash+=f;equity+=f;day[5]+=f;
       }
    };
    if(tape)settle(1);
    auto fill=[&]''')
    change('double sum=0;','''if(tape)settle(2);
    double sum=0;''')
    change('record(j,units,deal,fee,active?1:3);','''record(j,units,deal,fee,active?1:3);
    if(n<=capacity)orders[(n-1)*10+9]=reduce?1:2;''')
    # Optional harder operational limit. It is not a stop-loss, and is never applied to a close retrospectively.
    if guard:
        change('sort(todo.begin(),todo.end());','''sort(todo.begin(),todo.end());
        double plannedSpot=0;
        for(int j:todo)if(!fut(j))plannedSpot+=goal[j];
        double shortCeil=.05*max(0.,equity-max(plannedSpot,spot));
        for(int j:todo)if(fut(j))goal[j]=max(goal[j],-shortCeil);''')
        change('if(reduce && fabs(units)>fabs(q[j]))units=-q[j];','''if(reduce && q[j]<0 && units>=0 && amount+1.e-7>=fabs(budget)){
           units=ceil(amount/p/lot-1.e-8)*lot;
        }
        if(reduce && fabs(units)>fabs(q[j]))units=-q[j];''')
    # The existing risk flag tests all adverse intraday marks combined.
    change('double nav=cash+mark,trough=cash+bad;', '''double nav=cash+mark,trough=cash+bad;
    double leader=0,next=0;
    for(int j:held){
       double v=-q[j]*px(1,j);
       if(v>leader){next=leader;leader=v;}
       else if(v>next)next=v;
    }
    day[17]=leader;day[18]=leader+next;
    day[19]=nav-day[1]-.05*(day[2]+day[3]);
    day[20]=trough-badspot-maint;
    day[21]=(day[1]+day[2]+day[3]>nav+1e-7);''')
    if not legacy_close:cpp=exact_exit(cpp)
    if fractional:
        # A continuous-quantity diagnostic has no lot. A tiny artificial lot
        # otherwise leaves sub-cent residues that can block an entire reversal.
        assert not guard and not legacy_close
        change('double units=copysign(floor(amount/p/lot+1.e-8)*lot,budget);',
               'double units=copysign(amount/p,budget);')
        change('if(fabs(q[j])<lot*1.e-6)q[j]=0;','')
    with tempfile.TemporaryDirectory() as temp:
        path=temp+'/engine.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-x','c++','-','-o',path],input=cpp.encode(),check=True)
        s=ct.CDLL(path).sim;s.argtypes=engine.argtypes;s.restype=ct.c_int
    return s
def risk(v,cap):
    prev=np.maximum(np.r_[cap,v[:-1,0]],1.e-8)
    room=v[:,19];top=v[:,17];two=v[:,18];short=v[:,3]
    jump=lambda a,b:int(((a>1.e-9)&(1.05*a*b>=room)).sum())
    return dict(hit500=jump(top,5),hit1131=jump(top,11.31),hit2x500=jump(two,5),hitall200=jump(short,2),
                minroom=np.min(v[:,20]/prev),over1x=int(v[:,21].sum()),forced=int(v[:,22].sum()),
                miss=int(v[:,23].sum()),clipped=int(v[:,24].sum()))
def simulate(m,plan,period,cap=100,lag=2,mult=1.,minorder=5.,part=.0002,participation=.0001,
             tape=None,mode='summary',guard=False,fractional=False,legacy_close=False):
    assert not fractional or tape is None
    window=SPANS[period] if isinstance(period,str) else period
    a,b=[m.idx.get_loc(v) if not isinstance(v,(int,np.integer)) else int(v) for v in window]
    i,w=plan
    assert a>=lag and b<m.t and len(i)==m.t and i.dtype==np.int32 and w.dtype==np.float64 and i.shape==w.shape
    assert i.flags.c_contiguous and w.flags.c_contiguous and m.buf.flags.c_contiguous and m.rules.flags.c_contiguous
    v=np.zeros((b-a+1,25),float)
    full=mode=='full';size=(b-a+1)*min(220,2*m.n)+10 if full else 0
    o=np.zeros((size,10),float)
    if tape is not None:assert tape.shape==(6,m.t,m.n) and tape.dtype==np.float64 and tape.flags.c_contiguous
    n=kernel(guard,fractional,legacy_close)(m.buf.ctypes.data,m.rules.ctypes.data,m.t,m.n,i.ctypes.data,w.ctypes.data,i.shape[1],a,b,a+lag-2,1,lag,
        cap,mult,part,minorder,0.,None,None,v.ctypes.data,o.ctypes.data,len(o),0,None if tape is None else tape.ctypes.data,participation)
    assert n>=0 and np.isfinite(v).all()
    if mode=='array':return v
    stats={**measure(v,cap),**risk(v,cap)}
    if mode=='summary':return stats
    y=pd.DataFrame(v,index=m.idx[a:b+1],columns=m.names+EXTRA).rename_axis('date')
    if mode=='days':return stats,y
    assert full and n<=size
    df=pd.DataFrame(o[:n],columns='time id units price cost position kind cash signal session'.split())
    df['id']=df.id.astype('i')
    for field in ['time','signal']:df[field]=m.idx[df[field].astype(int)]
    df.loc[df.kind==2,'signal']=pd.NaT
    df.loc[df.kind==2,'session']=0
    df['symbol']=np.array(m.symbol)[df.id]
    return stats,y,df
