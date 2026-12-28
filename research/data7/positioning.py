"""One independent market signal family. Binance archives may be unordered and have gaps."""
from collect import *
def available(x):
    prefix='data/futures/um/daily/metrics/'+x+'USDT/'
    files=[];last=''
    for i in range(10):
        uri=S3+prefix+('&marker='+quote(last) if last else '')
        raw=fetch('oi/'+x+str(i)+'.xml',uri)
        t=ET.fromstring(raw);files.extend(v.text for v in t.findall('./{*}Contents/{*}Key') if v.text.endswith('.zip'))
        if t.findtext('./{*}IsTruncated')=='false':break
        last=t.findtext('./{*}NextMarker')
    else:raise ValueError('incomplete metrics listing')
    return [(x,path) for path in files if '2021-01-01'<=path[-14:-4]<'2026-12-27']
def collect_one(arg):
    x,path=arg
    uri=CDN+quote(path)
    body=fetch(path,uri)
    z=zipfile.ZipFile(io.BytesIO(body))
    day=path[-14:-4]
    records=list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8-sig')))
    valid={};mis=0;bad=0;other=0;dup=0
    stamps=[]
    for r in records:
        if r['symbol']!=x+'USDT':other+=1;continue
        stamp=r['create_time']
        if not stamp.startswith(day):mis+=1;continue
        if stamp in valid:dup+=1
        stamps.append(stamp)
        try:
            values=tuple(float(r[k]) for k in ('sum_open_interest','sum_open_interest_value','count_long_short_ratio'))
        except (ValueError,TypeError):
            bad+=1;continue
        if not all(np.isfinite(v) and v>0 for v in values):bad+=1;continue
        if stamp in valid and valid[stamp]!=values:valid[stamp]=None
        else:valid[stamp]=values
    order=sorted(k for k in valid if valid[k] is not None)
    last=order[-1] if order else ''
    oi,usd,ls=valid[last] if last else (None,None,None)
    meta=dict(symbol=x,date=day,url=uri,sha256=sha(body))
    row=dict(symbol=x,date=day,rows=len(records),valid=len(order),invalid=bad,duplicate=dup,other=other,wrongday=mis,
       unordered=int(stamps!=sorted(stamps)),last=last,oi=oi,usd=usd,accounts=ls)
    return [(meta,row)]
def main():
    tasks=available('BTC')+available('ETH')
    print(Counter(x for x,p in tasks),flush=True)
    records=jobs(tasks,collect_one,workers=4)
    records.sort(key=lambda t:(t[0]['symbol'],t[0]['date']))
    write(IN/'open_interest_sources.csv',[r[0]for r in records])
    write(IN/'open_interest.csv',[r[1] for r in records])
    print('total',len(records),'of',len(tasks))
    assert len(records)==len(tasks)
if __name__=='__main__':main()
