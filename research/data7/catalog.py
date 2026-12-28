"""Public Binance directory and venue rules. Only inputs/ contains raw snapshot material."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json,csv,hashlib,time,sys,datetime as dt
from urllib.request import urlopen
from urllib.parse import quote
HERE=Path(__file__).resolve().parent
IN=HERE/'inputs'
LAB=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def load(path):return list(csv.DictReader(open(path)))
def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def catalogs():
    IN.mkdir(exist_ok=True,parents=True)
    (IN/'discovery').mkdir(exist_ok=True)
    sources=[];assets=[];rules=[]
    def fetch(url,file):
        p=IN/'discovery'/file
        if not p.exists():
            b=urlopen(url,timeout=60).read()
            p.write_bytes(b)
        b=p.read_bytes()
        sources.append(dict(file=file,sha256=sha(b),url=url))
        return b
    for side,tag,url in [('perp','futures/um','https://fapi.binance.com/fapi/v1/exchangeInfo'),('spot','spot','https://data-api.binance.vision/api/v3/exchangeInfo')]:
        old=load(LAB/'inputs'/('data/contracts.csv' if tag!='spot' else 'spot/bn_symbols.csv'))
        listed={x['symbol'] for x in old}
        raw=json.loads(fetch(url,side+'.json'))
        specs={x['baseAsset']:x for x in raw['symbols'] if x['symbol'].endswith('USDT') and x['quoteAsset']=='USDT'}
        for symbol,x in specs.items():
            f={i['filterType']:i for i in x['filters']}
            lot=f['LOT_SIZE'];m=f.get('MARKET_LOT_SIZE',lot)
            non=f.get('NOTIONAL') or f.get('MIN_NOTIONAL') or {}
            rules.append(dict(side=side,symbol=symbol,stamp=raw['serverTime'],onboard=x.get('onboardDate',''),delivery=x.get('deliveryDate',''),
              kind=x.get('underlyingType',''),status=x['status'],minimum=non.get('notional',non.get('minNotional',0)),
              step=max(float(lot['stepSize']),float(m['stepSize'])),qtymin=max(float(lot['minQty']),float(m['minQty'])),
              max_market_qty=m['maxQty'],tick=f['PRICE_FILTER']['tickSize']))
        names=set();last='';i=0
        while True:
            uri='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/'+tag+'/monthly/klines/'
            if last:uri+='&marker='+quote(last,safe='/')
            tree=ET.fromstring(fetch(uri,f'{side}{i}.xml'))
            for v in tree.findall('./{*}CommonPrefixes/{*}Prefix'):
                if v.text.endswith('USDT/'):names.add(v.text.split('/')[-2][:-4])
            if tree.findtext('./{*}IsTruncated')=='false':break
            key=tree.findtext('./{*}NextMarker')
            assert key and key!=last and i<6
            last=key;i+=1
        print(side,len(names), 'not in API',sorted(names-specs.keys()),'API missing monthly',sorted(specs.keys()-names)[:25],flush=True)
        for sym in sorted(names | specs.keys() | listed):
            assets.append(dict(side=side,symbol=sym,monthly=int(sym in names),api=int(sym in specs),original=int(sym in listed),
                                kind=specs.get(sym,{}).get('underlyingType','')))
    write(IN/'assets.csv',assets);write(IN/'rules.csv',rules);write(HERE/'discovery.csv',sources)
if __name__=='__main__':catalogs()
