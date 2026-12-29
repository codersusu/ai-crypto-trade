"""Only the sizing limit changes. Patch known sites of R11 in memory and leave its bytes untouched.
All weights and gates are supplied from plan12. Extra information is diagnostic, never a signal.
"""
import ctypes as ct
from functools import lru_cache
import subprocess
import tempfile
from dataclasses import dataclass

from plan12 import *
import engine11 as raw
from engine11 import ptr,Result,S,X,A
from intraday11 import Hours
from coreclock11 import configure

TESTS={**raw.TESTS,'latest':{'latest':True},'loose':{'capacity':10.}}
EXTRA=('im_days im_blocked mark_days mark_blocked add_over_k over_k first5 first10 fatal code leader '
       'room10 pair_room broad_room long50 joint100 combined_room long_room '
       'worst_hour worst_asset flat_l incomplete_l flat_s incomplete_s').split()
IDX={k:i for i,k in enumerate(EXTRA)}


def source():
    assert sha(raw.CPP)=='fa52892423dd3b470f730abf8b23c758f47cdfa1f44bedfe2fe9d39872da5f9b'
    s=raw.CPP.read_text()
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    change('struct Position {','enum Extra { '+', '.join(k.upper() for k in EXTRA).replace('LEADER','MAIN_ASSET')+
           ', NZ };\nstruct Position {\n int zeroDay=-2;')
    change('int run11(', 'int run12(')
    change('int maxTrades,double* assets) {','''int maxTrades,double* assets,double* audit) {
 const double K=params[14];
 const bool tighten=params[15]!=0;''')
    change('double* z=output+(d-first)*NS;', '''double* z=output+(d-first)*NS;
   double *trail=audit+(d-first)*NZ;
   trail[ROOM10]=trail[LONG_ROOM]=trail[BROAD_ROOM]=trail[PAIR_ROOM]=1.;
   trail[COMBINED_ROOM]=1.;
   trail[MAIN_ASSET]=trail[WORST_ASSET]=-1;
   auto stop=[&](int hour,int reason,int j){
      trail[FATAL]=hour;trail[CODE]=reason;trail[MAIN_ASSET]=j;
      return nt;
   };''')
    change('if(d0<=0)return -3;', 'if(d0<=0)return stop(t,3,-1);')
    change('if(eq<=0)return -4;', 'if(eq<=0)return stop(t,4,-1);')
    change('if(value<=0.)return -5;', 'if(value<=0.)return stop(t,6,leader);')
    change('if(h==1||h==2||!daily){','''bool added=false;
     if(h==1||h==2||!daily){''')
    change('double gross=0.,equity=cash,sum=0.;','''double gross=0.,equity=cash,sum=0.;
       double markGross=0.,markEquity=cash,markSum=0.;''')
    change('equity+=v;gross+=fabs(v);','''equity+=v;gross+=fabs(v);
         // Only the last completed hour is observable here. Unknown marks use the open.
         const double mc=h>0?at(j,h-1,CLOSE):0.;
         const double lastMark=mc>0.?mc:ref;
         markEquity+=lastMark*b.units;
         markGross+=fabs(lastMark*b.units);''')
    change('if(!cut && !(h==1&&(daily||b.cycleDay==d)) && !b.retry)sum+=fabs(w-b.units)*ref;', '''if(!cut && !(h==1&&(daily||b.cycleDay==d)) && !b.retry){
            sum+=fabs(w-b.units)*ref;
            markSum+=fabs(w-b.units)*lastMark;
         }''')
    change('const double scale=min(1.,max(0.,equity-gross)/max(1.e-9,sum)/(1.+.0036*mult+.021));','''
       auto available=[&](double eq,double nominal,double ask){
         // A unit of new exposure requires 1/K plus the same fee and price reserve at every K.
         return min(1.,max(0.,eq-nominal/K)/max(1.e-9,ask)/(1./K+.0036*mult+.021));
       };
       const double byOpen=available(equity,gross,sum);
       const double byMark=available(markEquity,markGross,markSum);
       const double scale=tighten?min(byOpen,byMark):byOpen;
       if(canTrade&&sum>1.e-8){
          if(byOpen<1.)trail[IM_DAYS]=1.;
          trail[IM_BLOCKED]+=sum*(1.-byOpen);
          if(byMark<byOpen){trail[MARK_DAYS]=1.;trail[MARK_BLOCKED]+=sum*(byOpen-byMark);}
       }''')
    change('if(!b.retry)attempt(j,w-v,false,w,scale);','''if(!b.retry){
                 attempt(j,w-v,false,w,scale);
                 if(b.units!=v)added=true;
            }''')
    change('b.anchor=b.newAnchor;', '''if(b.before!=0. && b.newAnchor==0.){
            if(b.zeroDay!=d-1){
               trail[b.before>0?FLAT_L:FLAT_S]++;
               if(b.units!=0.)trail[b.before>0?INCOMPLETE_L:INCOMPLETE_S]++;
            }
            b.zeroDay=d;
         }
         b.anchor=b.newAnchor;''')
    change('int leader=-1;', 'int leader=-1; double longs=0.;')
    change('shorts+=s;','''shorts+=s;
       longs+=max(0.,max(b.before,b.units)*.95*lo);''')
    change('if(loss<=0.)z[BREACH]++;','''if(loss<=0.){z[BREACH]++;trail[FIRST5]=t;}
        if(loss<=.05*used && !trail[FIRST10])trail[FIRST10]=t;
        trail[ROOM10]=min(trail[ROOM10],(loss-.05*used)/priorNAV);
        double pairSlack=(loss-5.*(one+two))/priorNAV;
        double broadSlack=(loss-2.*shorts)/priorNAV;
        double combined=(loss-.5*longs-shorts)/priorNAV;
        if(min(pairSlack,broadSlack)<min(trail[PAIR_ROOM],trail[BROAD_ROOM])){
           trail[WORST_HOUR]=t;trail[WORST_ASSET]=leader;
        }
        trail[PAIR_ROOM]=min(trail[PAIR_ROOM],pairSlack);
        trail[BROAD_ROOM]=min(trail[BROAD_ROOM],broadSlack);
        trail[LONG_ROOM]=min(trail[LONG_ROOM],(loss-.5*longs)/priorNAV);
        trail[COMBINED_ROOM]=min(trail[COMBINED_ROOM],combined);
        if(longs>0.&&loss<=.5*longs)trail[LONG50]=1.;
        if(combined<=0.)trail[JOINT100]=1.;''')
    change('if(value<=0.)return stop(t,6,leader);','''if(z[BREACH]>0.)return stop(t,5,leader);
     if(value<=0.)return stop(t,6,leader);
     if(gross>K*value+1.e-6){trail[OVER_K]++;if(added)trail[ADD_OVER_K]++;}''')
    return s


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/'margin.so'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC','-x','c++',
                        '-','-o',str(lib)],input=source().encode(),check=True)
        fn=ct.CDLL(str(lib)).run12
    fn.argtypes=[*raw.kernel().argtypes,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


@dataclass
class PathResult(Result):
    extra:np.ndarray
    stop:int
    initial:float

    def custom(self,k):
        return self.extra[:,IDX[k]]


class Engine:
    def __init__(self):
        self.m=m=Day()
        self.plans,self.info=load(m)
        self.h=h=Hours(m)
        self.e=configure(m,h)
        self.roots,self.codes=np.unique(m.roots,return_inverse=True)
        self.request=self.e.prepare(raw.Case('C',weight=1.),m.start)
        kernel()

    def run(self,name,period='whole',test='base',capital=CAP,trace=False,attr=False,override=None):
        c=CASES[name]
        i,w=self.plans[name] if override is None else override
        m=self.m
        start,end=m.span(period)
        assert 0<start<=end<m.t and capital>0
        s=dict(fund=0,lag=0,extra=0,mult=1.,capacity=1.,minimum=5.,penalty=.05,halt=None,latest=False)
        s.update(TESTS[test])
        halt=0 if s['halt'] is None else m.date.get_loc(s['halt'])
        p=np.array([capital,s['mult'],s['capacity'],s['minimum'],s['penalty'],1.,
                    s['lag'],0,s['fund'],0,1,0,0,halt,c.ceiling,int(s['latest'])],dtype='d')
        empty,ws,keys,day,evt=self.request
        assert day and not evt
        n=end-start+1
        size=32*n if trace else 0
        for _ in range(2):
            days=np.zeros((n,len(S)))
            extra=np.zeros((n,len(EXTRA)))
            trades=np.zeros((size,len(X))) if trace else None
            assets=np.zeros((m.n,len(A))) if attr else None
            filled=kernel()(ptr(m.addr),ptr(self.e.day),ptr(self.e.bars),ptr(m.rule),ptr(i),ptr(w),w.shape[1],
                        ptr(empty),ptr(ws),ws.shape[1],ptr(keys),m.n,start,end,ptr(p),ptr(days),
                        ptr(trades),size,ptr(assets),ptr(extra))
            assert filled>=0,(filled,name,period,test)
            if trace and filled>size:
                size=filled
                continue
            assert filled==int(days[:,S.index('fills')].sum()+days[:,S.index('forced')].sum())
            stop=int(extra[:,IDX['fatal']].max())
            if stop:
                k=stop//24-start
                assert (days[:k,0]>0).all() and (days[k:,0]==0).all()
                days=days[:k+1]
                extra=extra[:k+1]
            else:assert (days[:,0]>0).all()
            return PathResult(days,None if not trace else trades[:filled].copy(),assets,start,end,extra,stop,capital)
        raise AssertionError('The trace buffer did not converge')
