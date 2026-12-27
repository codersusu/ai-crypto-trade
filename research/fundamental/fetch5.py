"""Optional downloader. Run in an empty scratch folder. Existing responses are immutable."""
from pathlib import Path
import urllib.request,urllib.parse,time
import gzip,hashlib,datetime,json,csv
# Symbol, Llama identifier, rationale. Explicit L2 governance token proxies for chain adoption.
CHAINS = {'ETH':'Ethereum','TRX':'Tron','BNB':'BSC','SOL':'Solana','AVAX':'Avalanche','NEAR':'Near','CELO':'Celo','ARB':'Arbitrum','OP':'Optimism','SUI':'Sui','APT':'Aptos','TON':'TON','SEI':'Sei','ADA':'Cardano','FTM':'Fantom','ALGO':'Algorand','HBAR':'Hedera','CRO':'Cronos','DOT':'Polkadot','INJ':'Injective','POL':'Polygon','KAVA':'Kava','XRP':'XRPL','XLM':'Stellar','XTZ':'Tezos','VET':'VeChain','RONIN':'Ronin','HYPE':'Hyperliquid','STRK':'Starknet'}
BASE={'stable':'https://stablecoins.llama.fi/stablecoincharts/','tvl':'https://api.llama.fi/v2/historicalChainTvl/'}
def fetch():
    dest=Path('test.json')
    if not dest.exists():
        with urllib.request.urlopen(BASE['stable']+'all',timeout=30) as req:
            b=req.read()
        assert isinstance(json.loads(b),list)
        dest.write_bytes(b)
    for key,prefix in BASE.items():
        for sym,chain in CHAINS.items():
            dest=Path('raw')/f'{key}.{sym}.json.gz';dest.parent.mkdir(exist_ok=True)
            if dest.exists():continue
            url=prefix+urllib.parse.quote(chain,safe='')
            for attempt in range(2):
                try:
                    with urllib.request.urlopen(url,timeout=18) as req:
                        b=req.read()
                    x=json.loads(b);assert isinstance(x,list)
                    dt=datetime.datetime.now(datetime.timezone.utc).isoformat()
                    with gzip.open(dest,'wt') as f:json.dump({'source':url,'raw_sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'download':dt,'data':x},f)
                    print(sym,key,len(x),flush=True);break
                except Exception as e:
                    print(sym,key,type(e),str(e),flush=True)
                    if isinstance(e,urllib.error.HTTPError) and e.code in [400,403,404]:break
                    time.sleep(2.)
            time.sleep(.2)
if __name__=='__main__':fetch()
