"""One month-end observation and the worst daily drawdown of each calendar month."""
from flow8 import np,pd,CAPS,MAIN,SPANS,Book,Lab,locked,write
from execution8 import run,sessions,scenario
from accounts8 import ALL
from compare8 import SOURCES


def main():
    m = Book()
    base,drop,_,_ = locked(Lab(m))
    tape = sessions(m)
    tables = []
    for pool,fund,mode in SOURCES:
        books = base if pool=='base' else drop
        with scenario(m,tape,fund):
            for period in MAIN:
                dated = m.idx[slice(*m.idx.slice_locs(*SPANS[period]))]
                month = dated.to_period('M')
                for name in ALL:
                    for cap in CAPS:
                        a = run(m,books,name,period,cap,tape=tape,mode='array')
                        assert len(a)==len(dated)
                        nav = a[:,0]
                        peak = np.maximum.accumulate(np.r_[cap,nav])[1:]
                        x = pd.DataFrame(dict(month=month,nav=nav,dd=1.-nav/peak,trades=a[:,6]))
                        stats = x.groupby('month',sort=True).agg(nav=('nav','last'),dd=('dd','max'),orders=('trades','sum'))
                        tables.append(stats.reset_index().assign(name=name,cap=cap,period=period,mode=mode))
        print('month-end',mode,flush=True)
    write('monthly.csv.gz',pd.concat(tables,ignore_index=True))


if __name__ == '__main__':
    main()
