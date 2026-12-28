# 日内交易研究

**第一阶段已锁定。** [研究依据、数据边界、14 个账户与预定检验](PROTOCOL.md) · [事前提交 d934a61](https://github.com/codersusu/ai-trade-lab/commit/d934a617e5c5f75a16ccd9ea57fcad4b8ab6b62d)

研究 1,000 USDT 小账户能否在 15 分钟至 4 小时持有期覆盖摩擦，及年化 50%–100% 是否有证据支持。研究目录独立于日频模拟。历史重复使用，不能充当前瞻记录。只读取公开市场数据，不连接交易账户。

## 数据复核

在本目录运行，使用 Linux、Python 3.12。缓存位于 `cache/`，不提交原始档案。下列命令按固定样本下载。重新抓取滚动公告目录时需要另存副本，以免最新页面替换已发表的索引。

```bash
python3 -m pip install -r requirements.txt
python3 archive.py m1 mark fund m5 premium --check
python3 archive.py oi
python3 external.py events
python3 news.py --data
python3 panel.py m1 m5 mark premium fund
python3 book.py
```

[已选公告与时间戳](sources/announcements.csv)可直接复用。目录抓取为 `python3 external.py news`，标题解析及详情核对为 `python3 news.py --select`。共核对 211 条公告、347 个合约事件。两个公开时间相差不超过一分钟，仍有正文可能被编辑。[目录页](sources/cms.csv) · [详情页](sources/details.csv) · [两类清算来源](sources/events.csv)

数据来自 [Binance Public Data](https://github.com/binance/binance-public-data)、[Tardis](https://tardis.dev/)、[Ironflow (ironflow.sh)](https://huggingface.co/datasets/ironflow/hyperliquid-liquidations)。Ironflow 历史数据遵循 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，仅用于非商业事后研究。

