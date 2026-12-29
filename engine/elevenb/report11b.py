"""Small offline comparison tool, with end-of-week samples for display only."""
from plan11b import *


def build():
    frame=read(DEST/'decision.csv').set_index('name')
    fields=['whole','late','restart','whole_dd','late_dd','whole_joint','late_joint','whole_none','late_none',
            'early','middle','wins_C','wins_cash80','pass_margin','pass_leader','whole_final','over50',
            'whole_turnover','pass_stress','whole_peak_gross','whole_hourdd','whole_pair','whole_all_short']
    data=json.loads(frame[fields].to_json(orient='index',double_precision=6))
    nav=read(DEST/'nav.csv.gz')
    for period in ('whole','late'):
        d=nav[nav.period==period].pivot(index='day',columns='name',values='nav').sort_index()
        i=np.r_[np.arange(6,len(d)-1,7),len(d)-1]
        for name in frame.index:
            data[name][period+'Path']=[1000]+d[name].iloc[i].round(1).tolist()
    t=Path(__file__).with_name('compare.html.in').read_text()
    assert t.count('__DATA__')==1
    return t.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    dest=DEST/'compare.html'
    html=build()
    if '--verify' in sys.argv:assert html==dest.read_text()
    else:dest.write_text(html)
    print('Offline table',len(html.encode('utf-8')),'bytes')
