# 加密货币日内交易 · 公开策略、成交与成本复核

本轮研究还在进行。已经能确定，前次给 BTC、ETH 的成交摩擦留得偏多。普通用户的主动成交佣金有官方费率依据，价差和附加滑点需要分开估算。部分低周转规则在特定年份、特定市场赚到钱。还要检验跨年表现、进入市场的时间，以及别人能不能照着做。

[事前登记与修订](PLAN.md) · [来源与采纳理由](sources/references.csv) · [第一轮日内研究](../README.md) · [日频冻结点](https://github.com/codersusu/ai-trade-lab/tree/9c1f44fc0f92ef8fa174c76b00e8ac259620d24f)

## 这些规则从哪里来

- **X** 查看 Thread Reader 公开归档索引中的 293 个不同串文条目，来自 22 个有条目的账号。用 X 官方嵌入核对 8 条入选片段，涉及日开、放量收回和 VWAP。价值区只取得开头，测试版由本研究单独定量化。带主观判断的规则及时间窗、阈值补全逐条写入[规则表](PLAN.md#x-的具体可检验解释)。
- **Reddit** 公开提交存档中按帖子 ID 去重后有 861 条候选。剔除删除、移除和空内容后留 545 条，375 条匹配加密关键词，81 条还匹配至少五类规则或绩效关键词。选用 [3 小时 EMA](https://www.reddit.com/r/algotrading/comments/1uqlrwn/)、[HA 短线](https://www.reddit.com/r/Daytrading/comments/1up8mkh/)和[纽约突破](https://www.reddit.com/r/algotrading/comments/1j9pxsr/)。高回报截图、不可见模型、依赖补款和股票期权的案例不能用来复算一个固定本金的加密账户。存档存在漏帖和限流。
- **YouTube** 原站无法直接完整访问。实际依据是创作者配有视频的页面、解说文字、公开笔记本和第三方复写脚本。以 [Trading Rush](https://tradingrush.net/best-bitcoin-trading-strategy-ever-with-proof-tested-100-times/) 为例，作者报告 BTC 上 100 笔约 62% 胜率，缺少可逐笔核对的完整账户记录。页面和对应视频只算一项主张。频道引用、脚本转述和作者亲述分别标明，未经观看的原视频没有当成已核实原件。
- **TradingView、GitHub 和论文** 第一批九个脚本检索页提供 194 个不同链接。优先找能落实到下单时间、方向、进出价的脚本，例如 [三重 Supertrend](https://www.tradingview.com/script/FUnOi1Nx/)、[Jesse RSI2](https://github.com/jesse-ai/example-strategies/blob/7c91e0a37bf62165790120d730442e4f6eb00364/RSI2/__init__.py)、[Freqtrade Scalp](https://github.com/freqtrade/freqtrade-strategies/blob/0e5ccccd543c2b1311b6efe829f419237cb5a26f/user_data/strategies/berlinguyinca/Scalp.py)。相关代码和文献为研究线索。移植到不同合约、加上执行与持有上限之后，测试的是移植后的规则。

以上数字描述检索过程。有限来源不能估计全行业的盈利率。[索引](sources/references.csv)列原帖或出版物、实际检查载体和证据级别。网页 SHA-256 指当时取得并解压后的响应，Reddit 指返回该帖的公开查询页，视频条目指配套网页或代码，GitHub 条目标明文件对象 ID。网页、归档或费率可能在复查时变化。未刊载整篇帖子、视频、脚本或钱包明细。

## 数据归属与边界

- 公开行情与费率来自 Binance、Bybit、Bitfinex、Bitstamp、Coinbase 及 Tardis 等。[数据清单](sources/)列字段、时间范围或下载地址。现场观察使用公开行情连接，未提交订单、接入交易账户或读取私有持仓。代码与数据处理在独立日内目录，保持日频冻结配置不变。
- 公开链上成交、清算与账户快照归属 [Hydromancer](https://hydromancer.xyz)，*Reservoir: Hyperliquid historical market data*，[说明](https://hydromancer.xyz/docs/reservoir)及[固定版本](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir/tree/07a48ec02af27c28c2927c880fed2dde40cf29c9)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅保留汇总统计、数据出处、核算和检验代码。本地对交易双方分别归集、去标识化、按月衔接，另对照强平专档。单个地址可对应多人，一人也可有多个地址，合约盈亏不等于持有人全部资产表现。
- 历史费率与小时参考数据由 **[Ironflow (ironflow.sh)](https://ironflow.sh)** 提供，[费率](https://huggingface.co/datasets/ironflow/hyperliquid-funding/tree/a3895200ebb85eeff92b1ffa8a00d9376844daae)与[小时快照](https://huggingface.co/datasets/ironflow/hyperliquid-open-interest/tree/062e78c347b472605d454c95c1b46ef48ef01a2b)采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，商用须另行获权。这里仅用于非商业历史研究，筛选两币、按支付时点对齐，标出预言机价的缺失和替代。另用 [ProbioticFarmer 分钟上下文](https://huggingface.co/datasets/ProbioticFarmer/hyperliquid-augmented-copytrading/tree/064bc5ea76a6f0db8dd5c2b66f598e925857784d)和交易所公开价格。许可与商用条件不能由本仓库其他代码的许可替代。
