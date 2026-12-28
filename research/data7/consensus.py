"""Reconcile flow and execution quantity only when channels agree. Exchange OHLC remain the main price panel."""
import pandas as pd,numpy as np
def select(r,row,hr,fields):
    flow_fields=['quote','taker']+fields
    def same(a,b,use=None):
        keys=flow_fields if use is None else use
        return bool(a is not None and b is not None and all(np.isclose(a[q],b[q],rtol=1.e-6,atol=1.e-8) for q in keys))
    def record(kind):
        f=r[r.kind==kind]
        return f.iloc[0] if len(f) else None
    raw=record('raw')
    agg=record('trades')
    minute=record('minute')
    if minute is not None and (minute.n!=1440 or minute.errors>0):minute=None
    hour=None
    if hr is not None and hr.n==24 and hr.errors==0:
        hour={k:hr[k+'_hr'] for k in ['o','h','l','c','quote','taker']+fields}
    info=dict(raw_rows=0 if raw is None else int(raw.n),id_breaks=0 if raw is None else int(raw.errors),
          agg_breaks=0 if agg is None else int(agg.errors),raw_vs_agg=same(raw,agg),raw_vs_day=same(raw,row),
          raw_vs_hour=same(raw,hour),raw_vs_minute=same(raw,minute),agg_vs_day=same(agg,row),minute_vs_hour=same(minute,hour))
    for k,obj,field in [('minute_duplicates',minute,'minute_duplicates'),('agg_range_breaks',agg,'raw_gaps'),
                        ('raw_reversals',raw,'unordered'),('agg_reversals',agg,'unordered')]:
        info[k]=int(obj[field]) if obj is not None and pd.notna(obj.get(field)) else 0
    info['raw_quote_relative_gap']=raw.reported/raw.quote-1 if raw is not None else np.nan
    for k,obj in [('raw',raw),('agg',agg),('minute',minute),('hour',hour)]:
        info[k+'_volume_vs_day']=obj['quote']/row.quote-1 if obj is not None else np.nan
        info[k+'_taker_share_vs_day']=obj['taker']/obj['quote']-row.taker/row.quote if obj is not None else np.nan
    info['raw_count_vs_day']=int(raw.n)-row.trades if raw is not None else np.nan
    info['hour_vs_day']=same(hour,row)
    info['minute_vs_day']=same(minute,row)
    # A shorter sequence can be internally ordered even when it stops early.
    # If all three candle amounts agree, never overwrite them with a shorter file.
    info['shorter_tape']=bool(info['raw_count_vs_day']<0 and not info['raw_vs_day'] and
             info['hour_vs_day'] and info['minute_vs_day'] and raw.quote<row.quote)
    verified=None;source=None
    info['minute_support']=bool(raw is not None and pd.notna(raw.get('supports_fills')) and raw.get('supports_fills'))
    if not info['shorter_tape'] and raw is not None and raw.unordered==0 and any(same(raw,test) for test in (row,agg,hour,minute)):
        # True fills take precedence, with agreement from at least one of the other sources.
        verified=raw;source='trades'
    elif (info['minute_support'] and raw.unordered==0 and same(raw,row,['o','c'])
          and raw.n>row.trades and raw.quote>row.quote):
        # All available trading minutes are contained in the raw tape and some Klines
        # show zero when there were real trades. Do not count three Kline feeds as votes.
        verified=raw;source='trades_minute_cover'
    elif (raw is not None and raw.errors==0 and raw.unordered==0 and raw.n>=row.trades
          and same(raw,row,['o','c'])):
        verified=raw;source='trades_contiguous'
    elif agg is not None and agg.errors==0 and info['agg_reversals']==0 and any(same(agg,test) for test in (row,hour,minute)):
        verified=agg;source='aggTrades'
    elif same(hour,minute,['o','h','l','c']+flow_fields):
        if raw is None or same(raw,minute):verified=minute;source='1m+1h'
    if verified is not None:
        assert 0<verified.l<=min(verified.o,verified.c)<=max(verified.o,verified.c)<=verified.h
        info['price_mismatch']=not same(verified,row,['o','h','l','c'])
        info['open_mismatch']=not same(verified,row,['o'])
        info['close_mismatch']=not same(verified,row,['c'])
    return verified,source,info
