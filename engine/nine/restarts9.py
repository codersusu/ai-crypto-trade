"""Re-enter from 1,000 USDT, flat, every calendar day with 720 subsequent days."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from lab9 import *
from tape9 import hours
from restarts8 import starts, stats, COLUMNS, summarize
from accounts9 import MAIN_FUNDS


def trial(name):
    offsets=starts(m,'daily')
    v=[stats(run(m,plans,name,(i,i+719),CAP,mode='array',tape=tape,gate=False),CAP) for i in offsets]
    frame=pd.DataFrame(v,columns=COLUMNS)
    assert frame.miss.sum()==0
    return frame.assign(name=name,cap=CAP,pool='base',start=m.idx[offsets],
            end=m.idx[offsets+719],monthly=np.isin(offsets,starts(m,'monthly')))


def main():
    global m,plans,tape
    m,r,pools,plans=load_locked()
    tape=hours(m)
    kernel()
    out=[]
    for fund in MAIN_FUNDS:
        with scenario(m,tape,fund):
            with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
                for k,frame in enumerate(workers.map(trial,ALL),1):
                    out.append(frame.assign(fund=fund))
                    if k%8==0:
                        print('cohorts',fund,k,flush=True)
    data=pd.concat(out,ignore_index=True)
    monthly=data[data.monthly]
    assert len(monthly)==len(ALL)*49*len(MAIN_FUNDS)
    assert len(data)==len(ALL)*1467*len(MAIN_FUNDS)
    write('restarts.csv.gz',data.drop(columns=['pool','cap']))
    write('start_summary.csv',pd.concat([summarize(monthly,'monthly'),summarize(data,'daily')])
          .drop(columns=['pool','cap']))
    print('independent flat starts',len(data),'of which monthly',len(monthly),flush=True)


if __name__=='__main__':
    main()
