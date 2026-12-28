"""用公开的候选截面和稀疏行情重建第十轮账户，只依赖 NumPy 和 pandas。"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict,deque
from itertools import product
import sys
import hashlib
import numpy as np
import pandas as pd
from selectors10 import independently
from oracle10 import reference,decide

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine/nine'))
from reconstruct9 import tranche,portfolio
from public9 import DAYS,END,exchange,Sparse

OUT=ROOT/'results/round10'
DATA=ROOT/'research/data10'
STANDARD=['core_limit','replace_open','replace_limit','replace_switch','sticky_limit','sticky_open','elastic_limit']
PERIODS={'whole':('2021-01-01',END),'late':('2025-01-01',END),'pair1':('2021-01-01','2022-12-31'),
         'pair2':('2023-01-01','2024-12-31'),'forward':('2023-01-01',END)}
FUNDS=['base','cap','none']


def read(p):
    return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')


def candidates(data,requested):
    # Begin with opportunities. Recompute the assignments before verifying them
    # against the public selection log. No performance field is loaded here.
    log=read(ROOT/'results/round9/admissions.csv.gz')
    admissions=read(OUT/'selection.csv.gz')
    for key in ('signal','symbol','rank'):
        assert log[key].equals(admissions[key])
    assert np.array_equal(admissions.days>0,log.positive|log.negative)
    assert np.array_equal(admissions.turn,log.median30)
    symbols=pd.Index(data['symbol'])
    d=DAYS.get_indexer(pd.to_datetime(log.signal))
    j=symbols.get_indexer(log.symbol)
    k=log['rank'].to_numpy()-1
    assert (j>=0).all() and (d>=6).all() and (d<len(DAYS)-2).all()
    assert np.array_equal(d+2,DAYS.get_indexer(pd.to_datetime(admissions.trade)))
    assert np.all(np.diff(72*d+k)>0)
    def grid(name,values,dtype,default):
        a=np.full((len(DAYS)-2,72),default,dtype=dtype)
        a[:6]=data[name]
        a[d,k]=values
        return a
    ids=grid('warm',j,int,-1)
    flow=grid('warm_flow',log.flow14,float,np.nan)
    turn=grid('warm_turn',admissions.turn,float,np.nan)
    days=grid('warm_days',admissions.days,int,0)
    today=grid('warm_today',admissions.today,bool,False)
    vol=np.full_like(flow,np.nan)
    vol[ids>=0]=data['vol']
    saved={key:admissions[key].to_numpy() for key in data['pools'] if key in admissions}
    queue=defaultdict(lambda:deque(maxlen=7))
    prior=defaultdict(set,{key:set(data[key+'_initial'])-{-1} for key in ('replace','sticky','weekly','duration')})
    plans={key:(np.full((len(ids),27),-1,int),np.zeros((len(ids),27))) for key in requested}
    baskets={key:[] for key in requested}
    start=0
    for t,row in enumerate(ids):
        ranked=row[row>=0].tolist()
        assert len(ranked)==len(set(ranked)) and len(ranked)>=36
        f=dict(zip(ranked,flow[t]))
        sigma=dict(zip(ranked,vol[t]))
        now=np.zeros(len(symbols),bool)
        now[row[today[t]&(row>=0)]]=True
        groups=independently(ranked,dict(zip(ranked,days[t])),now,dict(zip(ranked,turn[t])),
                             DAYS[t].weekday()==0,prior)
        for key in groups:prior[key]=set(groups[key])
        count=len(ranked)
        for key in requested:
            chosen=groups[key]
            baskets[key].append(chosen)
            q=queue[key]
            q.append(tranche(chosen,f,sigma))
            if t<6:continue
            if key in saved:
                expected={v for v,on in zip(ranked,saved[key][start:start+count]) if on}
                assert expected==set(chosen),(key,DAYS[t])
            longs,shorts=portfolio(q,chosen)
            goal=longs|{col:-.06 for col in shorts}
            columns,weights=plans[key]
            columns[t,:len(goal)]=list(goal)
            weights[t,:len(goal)]=list(goal.values())
        if t>=6:start+=count
    assert start==len(log)
    return plans,baskets


def inspect(case,start,date,market,symbols,plan,baskets,result,features,corr,flat):
    path,orders,state=result
    row=DAYS.get_loc(date)
    t=row-DAYS.get_loc(start)
    signal=row-2
    pool=case.split('_')[0]
    selected=baskets[pool][signal]
    base=baskets['core'][signal]
    print('UTC 执行日',date,'信号日',DAYS[signal].date())
    print('相对前 36 名新增',', '.join(symbols[j] for j in selected if j not in base) or '无')
    print('相对前 36 名移出',', '.join(symbols[j] for j in base if j not in selected) or '无')
    x=state[t]
    print(f'盘前总敞口 {x[0]:.2%}，最大空头 {x[1]:.2%}，前两空 {x[2]:.2%}，压力余量 {x[4]:.2%}')
    print(f'预计退出窗口数 {x[5]:.3f}，空头相关性 {x[6]:.3f}')
    tiers={-1:'固定混合',0:'原仓',1:'限仓',2:'半限仓'}
    mode={'short':'只限空','long':'只限多'}.get(case.split('_')[1],tiers[int(x[13])])
    print('持仓、退出、相关性、负费率、跳涨的信号强度',x[7:12].astype(int).tolist(),
          '所用信号最高预警',('绿','黄','红')[int(x[12])],'本账户仓位规则',mode)
    nav,op,paid,cost,damage=path[t,:5]
    # Reconstruct quantities from fills in integer lots. A terminal settlement
    # precedes the opening decision and cannot be left in the live inventory.
    steps=market.rules[:,1]
    units=np.zeros(len(symbols),dtype='i8')
    def book(mask):
        part=orders[mask]
        ids=part[:,2].astype(int)
        np.add.at(units,ids,np.rint(part[:,3]/steps[ids]).astype('i8'))
        return {int(j):units[j]*steps[j] for j in np.flatnonzero(units)}
    held=book((orders[:,0]<row)|((orders[:,0]==row)&(orders[:,1]==0)))
    after=book((orders[:,0]==row)&(orders[:,1]!=0))
    raw={int(j):w for j,w in zip(plan[0][signal],plan[1][signal]) if j>=0 and abs(w)>=1.e-10}
    goal,snapshot=decide(row,held,market.buf[0,row],op,raw,case.split('_')[1],features,corr,flat,0,0)
    np.testing.assert_allclose(x,snapshot,atol=1.e-8,rtol=1.e-9)
    print('合约，原始权重，风控后目标，盘前数量，调仓后数量，日末实际权重')
    for j in sorted(set(raw)|set(held)|set(after)):
        a=raw.get(j,0.)
        b=goal.get(j,0.)/op
        u,w=held.get(j,0.),after.get(j,0.)
        end=w*market.buf[1,row][j]/nav if w else 0.
        print(f'  {symbols[j]:>13}  {a:+.4%}  {b:+.4%}  {u:+.9g}  {w:+.9g}  {end:+.4%}')
    print(f'目标总敞口 {sum(map(abs,goal.values()))/op:.2%}，'
          f'日末总敞口 {sum(abs(u)*market.buf[1,row][j] for j,u in after.items())/nav:.2%}')
    print('成交记录按 UTC 时段、合约、数量、价格、成本排列。00 时条目为终止结清。')
    for _,hour,j,q,p,fee in orders[orders[:,0]==row]:
        print(f'  {int(hour):02}  {symbols[int(j)]:>13}  {q:+.10g}  {p:.10g}  {fee:.5f}')
    print(f'开盘权益 {op:.4f}，当日资金费 {paid:+.4f}，费用 {cost:.4f}，终止损失 {damage:.4f}，日末净值 {nav:.4f}')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--case',help='例如 replace_limit、sticky_limit、replace_switch')
    parser.add_argument('--period',choices=list(PERIODS))
    parser.add_argument('--fund',choices=FUNDS)
    parser.add_argument('--monthly',action='store_true',help='独立重启 49 次，每次持有 720 天')
    parser.add_argument('--all',action='store_true',help='核验所有公开的常规净值路径')
    parser.add_argument('--date',help='逐笔查看一个 UTC 调仓日，格式 YYYY-MM-DD')
    args=parser.parse_args()
    if not __debug__:parser.error('核验要求保留 Python 断言，请关闭 -O。')
    if args.all and (args.case or args.monthly or args.date or args.fund or args.period):
        parser.error('--all 需要单独使用。')
    if args.monthly and (args.date or args.period or args.case=='replace_flat'):
        parser.error('按月验证只支持固定的 49 个窗口，固定混合不参与。')
    for line in (DATA/'public10.sha256').read_text().splitlines():
        digest,file=line.split('  ')
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,file
    import json
    names=json.loads((OUT/'lock.json').read_text())['cases']+['duration_limit','replace_flat']
    if args.case and args.case not in names:parser.error('未知名称。请查看 decision.csv。')
    cases=names if args.all else [args.case] if args.case else ['replace_limit'] if args.monthly or args.date else STANDARD
    periods=list(PERIODS) if args.all else [args.period or ('forward' if args.case=='replace_flat' else 'whole')]
    funds=FUNDS if args.all else [args.fund or 'base']
    tests=[]
    for case,period,fund in product(cases,periods,funds):
        if case=='replace_flat' and period not in ('pair2','late','forward'):continue
        if case not in STANDARD[:4]+['replace_flat'] and period not in ('whole','late'):continue
        start,end=PERIODS[period]
        if args.date and not (start<=args.date<=end and args.date in DAYS.strftime('%Y-%m-%d')):
            parser.error('请选择本时间段内的日期。')
        tests.append((case,period,fund))
    if not tests:parser.error('该版本没有此区间的公开对照。')
    requested=sorted({n.split('_')[0] for n,_,_ in tests}|{'core','replace'})
    with np.load(DATA/'public10.npz',allow_pickle=False) as data:
        plans,baskets=candidates(data,requested)
        m,tape,pay=exchange(data)
        features=Sparse(data['features'],tape.lookup)
        corr=dict(zip(data['pools'],data['corr']))
        symbols=data['symbol']
    def simulate(name,fund,a,b,mix=None):
        key,rule=name.split('_')
        return reference(m,tape,pay[fund],plans[key],a,b,1000.,rule,features,corr[key],flat=mix)
    flat=None
    if 'replace_flat' in cases:
        state=simulate('replace_switch','base',*PERIODS['pair1'])[2]
        ratio=np.bincount(state[:,13].astype(int),minlength=3)/len(state)
        flat=ratio[0],ratio[1]+.5*ratio[2]
    if args.monthly:
        case,_,fund=tests[0]
        rows=[]
        for start in pd.date_range('2021-01-01','2025-01-01',freq='MS'):
            end=start+pd.Timedelta(days=719)
            path,_,_=simulate(case,fund,start,end)
            values=np.r_[1000.,path[:,0]]
            rows.append(dict(start=str(start.date()),end=str(end.date()),cagr=(values[-1]/1000.)**(365./720.)-1.,
                       dd=(1.-values/np.maximum.accumulate(values)).max(),fills=int(path[:,5].sum())))
        frame=pd.DataFrame(rows)
        ref=read(OUT/'restarts.csv.gz')
        ref=ref[ref.monthly&(ref.name==case)&(ref.fund==fund)].reset_index(drop=True)
        assert len(ref)==len(frame)==49
        for field in ('start','end'):assert frame[field].equals(ref[field])
        for field in ('cagr','dd','fills'):np.testing.assert_allclose(frame[field],ref[field],rtol=0.,atol=1.e-8)
        x=frame.cagr
        print(case,fund,f'49 次重启年化中位数 {x.median():.2%}，最低 {x.min():.2%}，最高 {x.max():.2%}，'
               f'达到 50% 的有 {(x>=.5).sum()} 次。窗口重叠。')
        return
    paths={}
    for case,period,fund in tests:
        a,b=PERIODS[period]
        result=simulate(case,fund,a,b,flat)
        if args.date:
            pool=case.split('_')[0]
            inspect(case,a,args.date,m,symbols,plans[pool],baskets,result,features,corr[pool],flat)
        paths[case,period,fund]=result[0][:,0]
    # The first read of published performance takes place after the simulations.
    reference_nav=read(OUT/'nav.csv.gz').set_index(['name','period','fund','date']).nav.sort_index()
    worst=0.
    for key,nav in paths.items():
        ref=reference_nav.loc[key]
        dates=pd.date_range(*PERIODS[key[1]]).strftime('%Y-%m-%d')
        assert np.array_equal(ref.index.to_numpy(),dates)
        err=abs(nav-ref.to_numpy()).max()
        assert err<1.e-6,(key,err)
        worst=max(worst,err)
        if not args.all or (key[0] in STANDARD and key[1:] == ('whole','base')):
            values=np.r_[1000.,nav]
            annual=(values[-1]/1000.)**(365./len(nav))-1.
            dd=(1.-values/np.maximum.accumulate(values)).max()
            print(*key,f'期末 {nav[-1]:.2f}，年化 {annual:.2%}，回撤 {dd:.2%}')
    count=sum(map(len,paths.values()))
    if args.all:assert count==len(reference_nav)
    print(f'已逐日核验 {len(paths)} 条路径、{count} 个账户日，最大净值差 {worst:.3g} USDT。')


if __name__=='__main__':main()
