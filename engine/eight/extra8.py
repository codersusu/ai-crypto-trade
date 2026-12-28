"""Additional execution coverage for membership perturbations and historical aliases."""
from flow8 import np,pd,DATA,IN,csv
from book import CACHE
from execution8 import sessions


def assign(tape, m, rows, suffix):
    day = m.idx.get_indexer(pd.to_datetime(rows.time,unit='ms'))
    ids = pd.Index(m.symbol).get_indexer('p.'+rows.symbol+suffix)
    valid = (day>=0)&(ids>=m.s)
    valid &= m.buf[0,day,ids]>0.
    slots = rows.slots.to_numpy(dtype='i')
    for h in (1,2):
        k = 2*h-2
        ok = (slots & (3 << (h-1))) == (3 << (h-1))
        accept = valid & ok & (tape[k,day,ids]<0.)
        px = rows['px'+str(h)].to_numpy()
        volume = np.minimum(rows['v'+str(h-1)].to_numpy(),rows['v'+str(h)].to_numpy())
        tape[k,day[accept],ids[accept]] = px[accept]
        tape[k+1,day[accept],ids[accept]] = volume[accept]


def wide_sessions(m):
    tape = sessions(m)
    pairs = pd.concat([csv(IN/'pairs.csv'),csv(IN/'tail.csv')], ignore_index=True)
    assert not pairs.duplicated(['symbol','time']).any()
    assign(tape,m,pairs,'')
    if m.expanded:
        assign(tape,m,pairs,'@')
        fields = ['symbol','time','slots','v0','v1','v2','px1','px2']
        # Several legacy codes are wholly absent from the current rule file.
        # Match the raw archive name at that date. These aliases never overlap.
        files = [CACHE/'tape_perp.csv',CACHE/'session_perp.csv',DATA/'hours_perp.csv.gz',
                 DATA/'edge_hours.csv.gz',DATA/'add_hours_perp.csv.gz',IN/'execution.csv']
        bars = pd.concat([csv(f,usecols=fields) for f in files],ignore_index=True)
        bars = bars.drop_duplicates(['symbol','time'])
        assign(tape,m,bars,'@')
    return tape
