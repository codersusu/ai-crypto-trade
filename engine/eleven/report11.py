"""Build the stand-alone, network-free Chinese research reader from the committed tables."""
from accounts11 import *
import sys
TEMPLATE=Path(__file__).with_suffix('.html.in')
NAMES={'C':'C · 核心换席限仓','E':'E · 同类优先留任','cash80':'80% C ＋ 20% 现金'}
TIERS_ZH={'front':'前 36 名','outer':'第 37–72 名','small':'第 73–150 名',
          'tail':'第 151 名以后','outside':'第 73 名以后','thin':'低流动性'}
TYPES={'control':'原有参照','daily':'日频分层','event':'七日事件','mix':'核心与日频组合',
       'risk':'容量和防挤空','fast':'快速脉冲','mix_fast':'核心与脉冲组合','slow':'滚动订单流',
       'mix_slow':'核心与滚动组合','pulse_control':'只看放量','time_control':'日频提前执行'}
EVENT_ZH=dict(flow='冷门强买',amount='放量低涨幅',absorb='吸收',rising='强买升温',early='严格预警',fade='冲高衰竭',
              weak='冷门弱势',outside10='强买不限制热度',earlyNow='严格预警提前执行')
SIDES={'L':'多头','S':'空头','B':'多空'}
RISK_LABELS={'normal':'','slots':' · 集中下单','guard':' · 防挤空','capacity':' · 容量限制','both':' · 双重限制'}
def title(c):
    if c.name in NAMES:return NAMES[c.name]
    style,interval,_=code(c.book)
    if style in SCANS:
        base={'fast':'脉冲','slow':'滚动','vol':'只看放量'}[style]+' '+str(interval)+'h'
    else:base={**TIERS_ZH,**EVENT_ZH}[c.book]
    return ('80% C ＋ ' if c.weight else '')+base+' · '+SIDES[c.side]+RISK_LABELS[c.risk]
def extract(a):
    return json.loads(a.to_json(orient='records',double_precision=8,force_ascii=False))
def tbl(k):
    return read(OUT/(k+'.csv'+('.gz' if (OUT/(k+'.csv.gz')).is_file() else '')))
def data(full):
    z=tbl('decision').set_index('name')
    d=tbl('nav')
    m=tbl('restarts')
    info={}
    for name in FAMILY:
        c=CASES_BY_ID[name]
        r=z.loc[name]
        a=dict(name=title(c),group=TYPES[c.family],focus=c.focus,roll=round(float(r.restart),8),above=int(r.over50))
        a['restarts']=(m[m.name==name].sort_values('start').cagr*10000).round().astype(int).tolist()
        for p in ['whole','late']:
            entry={k:r[p+'_'+k] for k in ('dd','hourdd','worst','max_short','slack','jump','shock','pair','all_short','outsize',
                   'exit_one_rate','exit_seven_rate','intraday','signed','turnover','trades','forced','miss',
                   'cost','price','fund','ratio','weighted_bps','even_bps','final','leader','leader_positive',
                   'leader_net','partial','breach10','peak_gross')}
            entry.update({k:r[p+'_'+k] for k in TESTS if k!='base'})
            entry['cagr']=r[p]
            a[p]=extract(pd.DataFrame([entry]))[0]
        info[name]=a
    # Integer cents keep plot storage modest. Headline statistics use the unrounded daily paths.
    for (name,period),b in d.groupby(['name','period']):
        a=info[name][period]
        a['nav']=[100000]+(b.nav*100).round().astype(int).tolist()
        assert len(a['nav'])==1+(2186 if period=='whole' else 725)
    assert len({v['name'] for v in info.values()})==len(info)==110
    e=tbl('discoveries')
    e['once']=tbl('events').query("name=='early' and `style`=='cooldown'").one.to_numpy()
    tape=tbl('alert_trace')
    trades=tape[tape.opened].sort_values(['hour','symbol'])
    assert len(trades)==5801 and trades.position_closed.all()
    # Store every comparable long opening, including all those without a heat label.
    fields=['symbol','hour','rank','rolling_rank','multiple','imbalance','start','duration','first_day',
            'cross_after_signal','gross','fee','fund','net','unit']
    log=json.loads(trades[fields].to_json(orient='values',double_precision=7,force_ascii=False))
    result=dict(accounts=info,episode=extract(tbl('capture')),early=extract(e),trades=log,fields=fields,
                clocks=extract(tbl('core_clock')),trace=extract(tbl('alert_check')),
                hold=extract(tbl('hold_clock')),horizon=extract(tbl('hold_events')),
                costs=extract(tbl('friction')),phase=extract(tbl('phase')),
                matched=extract(tbl('paired_cold').query("period=='whole' and group=='still_both' and side=='L'")),
                co=extract(tbl('paired_restarts')),reference=extract(tbl('intervals').query("period=='whole' and block==90")),
                tiers=extract(tbl('tier_signals').query("period=='whole' and horizon==7")),
                summary=extract(tbl('event_summary').query("period=='whole' and `style`=='cooldown'")))
    for k in ['timing','pulse_checks']:
        result[k]=extract(tbl(k)) if full or k=='pulse_checks' else []
    return result

def main():
    preview='--layout-test' in sys.argv
    values=data(not preview)
    payload=json.dumps(values,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    markup=TEMPLATE.read_text()
    assert markup.count('@@R11@@')==1
    output=OUT/'portfolio.html' if not preview else CACHE/'layout.html'
    output.write_text(markup.replace('@@R11@@',payload))
    print(output.name,output.stat().st_size)
if __name__=='__main__':main()
