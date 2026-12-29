# 加密货币日内交易 · 公开策略、成交与成本复核

本轮研究还在进行。已经能确定，前次给 BTC、ETH 的成交摩擦留得偏多。普通用户的主动成交佣金有官方费率依据，价差和附加滑点需要分开估算。部分低周转规则在特定年份、特定市场赚到钱。还要检验跨年表现、进入市场的时间，以及别人能不能照着做。

[29 条规则、出处与实测](tables/strategy_index.csv) · [事前登记与修订](PLAN.md) · [来源与采纳理由](sources/references.csv) · [第一轮日内研究](../README.md) · [日频冻结点](https://github.com/codersusu/ai-trade-lab/tree/9c1f44fc0f92ef8fa174c76b00e8ac259620d24f)

## 这些规则从哪里来

- **X** 查看 Thread Reader 公开归档索引中的 293 个不同串文条目，来自 22 个有条目的账号。用 X 官方嵌入核对 8 条入选片段，涉及日开、放量收回和 VWAP。价值区只取得开头，测试版由本研究单独定量化。带主观判断的规则及时间窗、阈值补全逐条写入[规则表](PLAN.md#x-的具体可检验解释)。
- **Reddit** 公开提交存档中按帖子 ID 去重后有 861 条候选。剔除删除、移除和空内容后留 545 条，375 条匹配加密关键词，81 条还匹配至少五类规则或绩效关键词。选用 [3 小时 EMA](https://www.reddit.com/r/algotrading/comments/1uqlrwn/)、[HA 短线](https://www.reddit.com/r/Daytrading/comments/1up8mkh/)和[纽约突破](https://www.reddit.com/r/algotrading/comments/1j9pxsr/)。高回报截图、不可见模型、依赖补款和股票期权的案例不能用来复算一个固定本金的加密账户。存档存在漏帖和限流。
- **YouTube** 原站无法直接完整访问。实际依据是创作者配有视频的页面、解说文字、公开笔记本和第三方复写脚本。以 [Trading Rush](https://tradingrush.net/best-bitcoin-trading-strategy-ever-with-proof-tested-100-times/) 为例，作者报告 BTC 上 100 笔约 62% 胜率，缺少可逐笔核对的完整账户记录。页面和对应视频只算一项主张。频道引用、脚本转述和作者亲述分别标明，未经观看的原视频没有当成已核实原件。
- **TradingView、GitHub 和论文** 第一批九个脚本检索页提供 194 个不同链接。优先找能落实到下单时间、方向、进出价的脚本，例如 [三重 Supertrend](https://www.tradingview.com/script/FUnOi1Nx/)、[Jesse RSI2](https://github.com/jesse-ai/example-strategies/blob/7c91e0a37bf62165790120d730442e4f6eb00364/RSI2/__init__.py)、[Freqtrade Scalp](https://github.com/freqtrade/freqtrade-strategies/blob/0e5ccccd543c2b1311b6efe829f419237cb5a26f/user_data/strategies/berlinguyinca/Scalp.py)。相关代码和文献为研究线索。移植到不同合约、加上执行与持有上限之后，测试的是移植后的规则。
- **中文社区和配对交易** 加入 [FMZ 的 Dual Thrust](https://www.fmz.com/strategy/12101)、[R-Breaker](https://www.fmz.com/strategy/23531) 及 [VeighNa 的参数版本](https://github.com/vnpy/vnpy_ctastrategy/blob/19ec06309ca982dbc9c3571fb61effe4463ba461/vnpy_ctastrategy/strategies/dual_thrust_strategy.py)。另查 TradingView 配对交易等 8 个主题，读了 6 页作者说明。用 [bratan2 的双时间窗信号](https://www.tradingview.com/script/ubEBOMfJ-statistical-pairs-trading-indicator/)与两个 GitHub 实现做双腿检验。两条 Reddit BTC/ETH 讨论的存档正文已移除，排除。

以上数字描述检索过程。有限来源不能估计全行业的盈利率。[索引](sources/references.csv)列原帖或出版物、实际检查载体和证据级别。网页 SHA-256 指当时取得并解压后的响应，Reddit 指返回该帖的公开查询页，视频条目指配套网页或代码，GitHub 条目标明文件对象 ID。网页、归档或费率可能在复查时变化。未刊载整篇帖子、视频、脚本或钱包明细。

**五个同市场的例子。** 选同一份 ETHUSDT 数据和 699 天，展示不同来源以及换手频率的差别。每行两种成本都从 1,000 USDT 重新下单。无摩擦列保留资金费。最后一列单独按可核实的版本次日重开至 2026 年 11 月底，时间长短不同。

|来源与本研究的解释|基准笔数|无摩擦累计|每边 5 + 1 bp 累计|基准压力回撤|版本公开后累计|
|---|---:|---:|---:|---:|---:|
|[X · 当日 VWAP 带顺势](https://x.com/KoroushAK/status/2102759722160120133)|343|+9.77%|+0.47%|6.74%|+0.21%|
|[Reddit · 纽约开盘区间突破](https://www.reddit.com/r/algotrading/comments/1j9pxsr/)|251|+3.32%|−3.40%|7.24%|−1.45%|
|[YouTube 配文 · MACD 回调](https://tradingrush.net/best-bitcoin-trading-strategy-ever-with-proof-tested-100-times/)|934|−3.30%|−21.05%|21.59%|−22.63%|
|[UT Bot · 跟踪止损](https://quantnomad.com/implementing-ut-bot-strategy-in-python-with-vectorbt/)|4,044|+33.90%|−52.03%|54.94%|无同期观察|
|[TradingView · 枢轴与 VWAP](https://www.tradingview.com/script/wmJ1ovZQ/)|339|+9.52%|+1.31%|4.59%|+9.24%|

上述例子不能用来比较平台。原作者可能交易不同的市场、方向和时段。所有主账户用相同的下单及风险口径，方便对照。[完整索引](tables/strategy_index.csv)包括全部 58 行、链接、版本日、样本长度、原始全期与近期结果。CSV 中收益与回撤按小数表示，金额与成交额按 USDT 表示。

## 公开研究怎样影响本轮判断

- **交易者之间有差别。** [Barber 等的台湾股票研究](https://doi.org/10.1016/j.finmar.2013.05.006)发现，事先可识别且持续赚到扣费后超额收益的日内交易者少于 1%。[巴西股指期货研究摘要](https://doi.org/10.2139/ssrn.3423101)所说的 97% 亏损，是特定新入场者中坚持超过 300 天的子样本。市场、筛选和分母都不同，不能用这两个百分比给币圈参与者定性。本轮直接追踪公开的加密合约成交，保留没有继续交易者。
- **净利、胜率、投入回报是三个问题。** [Gatto 的预印本摘要](https://doi.org/10.2139/ssrn.7676458)中，Hyperliquid 的 247,545 个钱包、5,193,148 段交易只覆盖 2026 年 8 月 8 日至 9 月 18 日，0.9999 以峰值名义金额为分母，不能当作账户净值或年化。[Raza 的学位论文摘要](https://openalex.org/W7221500393)分析 3,091 个钱包，控制同期吃单占比后，程序化行为分类与扣费后表现之间的系数缩小约 70%。这属于相关性，既不能识别真人或机器人，也不能推出换成挂单就能赚钱。
- **成交会吃掉回测优势。** [Albers 等](https://doi.org/10.1080/14697688.2025.2515933)在 Bybit 和 Binance 研究真实订单。文中市价单那组评估里，盘口失衡和领涨滞后策略相对简单盘口回放的损益恶化约 22% 和 34%。这是特定交易及评价时点的相对量，不能统一换成滑点。我们单独算点差、可见量、发送延迟、排队和落空的机会。
- **正面论文值得重做。** [Deprez 与 Frömmel](https://doi.org/10.1016/j.iref.2024.05.003)从 75,360 条规则出发，控制多重检验后发现样本外风险收益比可以改善。这里同时看现金收益、同等资金买入持有、压力回撤和共同抽样的检验结果。[Gaona 等](https://doi.org/10.3389/fams.2026.1888767)用树模型预测短期方向，把交易成本纳入标签。其加密资产示例采用约 100 **pips** 的固定单边成本，各报价单位不同，不能读成 100 bp 或照搬到币安永续。

## 同一批规则经得起怎样的费用

首批 21 条规则分别在 BTC、ETH 测试，共 42 个独立账户。以下是 **2025 年 1 月至 2026 年 11 月的 699 天**，每个账户各有 1,000 USDT。单腿目标 25%，上限再取前一分钟成交额的千分之一，按手数和最低额过滤。信号用完结分钟，通常延后 2 秒，取该秒首笔加不利成交差。单秒成交额的 1% 是成交容量代理，不能保证实际能排到。入场未成不追，退出逐秒重试，按持仓结算资金费。各行均重新运行，选出最高者只为展示上限。

|执行假设，费用为单边 bp|盈利数 / 42|期末中位数|期末最高|最高账户与年化|
|---|---:|---:|---:|---|
|0 佣金、0 成交差|25|1,002.26|1,338.99|ETH UT15，16.47%|
|2 + 0，成本门槛|5|952.87|1,064.33|ETH VW_TREND，3.31%|
|4.5 + 0，折扣|2|894.51|1,023.83|ETH VW_TREND，1.24%|
|5 + 0|2|889.63|1,016.12|ETH VW_TREND，0.84%|
|**5 + 1，基准**|**2**|**876.95**|**1,008.10**|**ETH VALUE，0.42%**|
|5 + 7，压力|0|792.91|993.44|ETH VALUE，−0.34%|
|5 + 1，等 10 秒|2|886.65|1,001.04|ETH VW_TREND，0.05%|
|5 + 1，等 120 秒|0|890.13|995.01|ETH VALUE，−0.26%|
|5 + 1，取秒内不利价|1|850.81|1,006.32|ETH VALUE，0.33%|
|5 + 1，取消单秒限量|0|861.64|998.74|ETH VALUE，−0.07%|
|5 + 1，聚合成交重建指标|2|874.53|1,008.10|ETH VALUE，0.42%|

- **两条盈利规则来自 X 的讨论。** 价值区改编 57 笔，赚 8.10，压力回撤约 2.0%。顺势均价 343 笔，赚 4.70，压力回撤约 6.7%。不计各自最佳五笔，分别亏约 24.9、42.8 USDT。2024 年独立重启分别亏 3.35 和 63.79。按可核实版本次日重启，价值区净亏 3.28，均价顺势只剩 44 笔、净赚 2.09。没有把早于规则发表的收益归为可事先跟随。
- **降费能挽回一部分损失。** BTC 的 RSI2 交易 2,504 笔，免摩擦余额 1,152.25，单边 2 bp 时 945.19。基准下价格盈利 110.81，佣金 374.63，成交差 74.93，最终 661.23。随着余额变化，实际下单量也会变化。不能把不同路径的盈亏简单相减当作费用。
- **持有时间与尾部。** 42 条基准路径中，最近段最长为 240.55 分钟，最差压力回撤 83.96%。原始全期最高余额 970.49，中位 662.07，全部亏损。即使拿掉佣金和成交差，全期最高年化也只有 9.29%。全期还有缺档期间约 73 小时才退出的一笔。把每个持仓分钟的成交价和标记价取同向最坏点，并再扣 10% 名义缓冲，原始全期最低剩余 77.87 USDT。该压力检查没有重现交易所维持保证金阶梯、自动减仓、穿仓分摊或平台故障，不能证明不会爆仓。

[BTC 逐情景](tables/btc_performance.csv.gz) · [ETH 逐情景](tables/eth_performance.csv.gz) · [BTC 现金校对](tables/btc_accounting.csv.gz) · [ETH 现金校对](tables/eth_accounting.csv.gz) · [执行算法](account.cpp) · [独立核账](ledger.py)

### 再加八条视频及公开脚本规则

[扩展策略](PLAN.md)包括 Joel、Ichimoku、三重 Supertrend、EmperorBTC 的枢轴点与 HA 等，单独处理脚本的实时和历史分支。合并 BTC、ETH 后共 **29 条规则 × 2 个合约**。每个账户单独从 1,000 开始，各阶段重新开户。只把主时限内的交易规则计入，另有三个慢速版本和两个对照。原始 USDT 合约结果如下，资金费始终保留。0 + 0 和 2 + 0 是对费用的假设检验。

|每边佣金 + 成交差，bp|全期盈利数 / 58|全期最高年化|近 699 天盈利数 / 58|近 699 天最高年化|
|---|---:|---:|---:|---:|
|0 + 0|31|13.79%|33|16.47%|
|2 + 0|6|4.84%|8|3.36%|
|4.5 + 0|1|2.99%|5|1.50%|
|5 + 0|1|2.62%|5|1.12%|
|**5 + 1**|**1**|**1.96%**|**4**|**0.68%**|
|5 + 7|0|−0.20%|1|0.24%|

- 近 699 天的四个盈利账户均为 ETH。PIVOT_VW 339 笔赚 13.09，EMP_HA 15 笔赚 8.76，VALUE 57 笔赚 8.10，VW_TREND 343 笔赚 4.70。依原仓位扣掉各自最好五笔，分别亏 20.60、18.70、24.93、42.76。用 10 秒、120 秒、不利成交价、取消单秒限量各重跑一次，盈利数为 4、2、3、2。基准中位余额 888.32。按 [58 条账户](tables/uncertainty_extended.csv)及[纳入六条历史山寨币组合](tables/uncertainty_joint.csv)分别校正，没有一个对现金的 95% 同时下界大于零。
- 为缓解把事后公开规则带回过去的偏差，再各自从可查发表日次日或样本起点的较晚者跑到 2026 年 11 月底。54 个有观察期，只有 ETH PIVOT_VW（+9.24%，1,004 笔）和 ETH VW_TREND（+0.21%，44 笔）盈利。后者公开于 2026 年 9 月，不外推年化。这仍是根据事后保留下来的公开内容选规则。

**有一条规则值得单独解释。** [PIVOT_VW](https://www.tradingview.com/script/wmJ1ovZQ/) 等 15 分钟线收盘，结合昨日枢轴支撑、当日成交量加权均价及随机 RSI 交叉，配合反向信号、收盘盈利超过 1% 或四小时退出。在 2,160 天中 ETH 由 1,000 至 **1,121.81**，压力回撤 6.99%，持仓时间占 6.18%。胜率 48.9%，中位持有 240 分钟，252 笔因成交等待等超过四小时，最长 240.23 分钟。BTC 同规则年化 −2.99%。

- [现金归因](tables/pivot_attribution.csv.gz)显示 ETH 价格赚 390.09，净收资金费 1.32，付佣金 224.67，成交差 44.93。成交额 449,338，按实际仓位每边可容忍的总成本约 **8.71 bp**，在 6 bp 基准上余约 2.71 bp。每笔只赚 0.113 USDT。多、空各 540 笔，净赚 66.76、55.05。
- 按入场年分摊同一条连续路径，2021 年至 2026 年 11 月各赚 **7.20、53.92、54.43、−10.93、−14.75、31.93**。按原仓位移除最佳年、最佳月、最好五笔，各剩 67.37、72.95、64.29。分年重开会改变可交易数量，所以和重新开户的收益不同。
- [全期区间](tables/uncertainty_whole.csv)采用相同日期同步取 5,000 组循环区块。30 日、90 日下，ETH 年化的单项 95% 区间分别为 [−0.99%, 5.16%]、[−0.80%, 4.88%]。在 58 个主账户中挑到一条赢家后，同时下界为 −2.80%、−2.44%。这还没有覆盖平台内未公开的失败尝试。单看正盈亏，无法判断能否重复。

[BTC 扩展](tables/btc_extra_performance.csv.gz) · [ETH 扩展](tables/eth_extra_performance.csv.gz) · [ETH 每笔](tables/eth_extra_tickets.csv.gz) · [计算与复核](pivot_evidence.py)

**信号能跨平台吗？** 看过盈利账户后，另用 2024-01-04 至 2026-11-30 的 1,062 日做[条件收益检查](tables/pivot_transfer.csv)。先在各自市场产生 ETH 信号，等一整分钟，再用有量分钟首价作价格代理。固定持有四小时，扣该场所的佣金、每边 1 bp 执行、跨越的资金费。不模拟止盈与反向退出，也不把重叠信号当成能同时成交的独立交易。

|ETH 的当地信号|有价格 / 触发|4h 价格变动，按方向 bp|4h 净额 bp，30 日区块 95% 区间|1h 净额 bp|
|---|---:|---:|---:|---:|
|币安 USDT|666 / 666|11.91|−0.09 [−9.68, 10.00]|−12.92|
|币安 USDC|644 / 645|12.88|+2.90 [−7.08, 13.23]|−10.26|
|Bybit USDT|668 / 668|11.05|−1.97 [−11.14, 7.81]|−13.71|

按相同的 666 个币安 USDT 时点和方向，USDC 有 565 次同向触发，Bybit 有 579 次。直接把这批时点投到两地，四小时均值分别为 +2.11、−1.43 bp。把每个信号故意推迟七天作同星期同钟点对照，三地均未分辨出显著的原信号优势。BTC 按当地信号四小时分别为 −6.55、−7.65、−11.53 bp。**ETH 的四小时价格变动在三地很接近，扣费后正负都出现。** 共用同一币种，不能把三站当三次独立成功。[触发级数据](tables/pivot_events.csv.gz)保留缺价，排除仅发生在对应统计量里。

### 每月选过去最赚钱的一条

过去半年赚过钱，能不能作为次月的依据？在每月开始前留出一天，只比较已公开版本覆盖此前 180 整天、完成交易至少 10 次的候选。排名第一的净余额不超过本金就持有现金。每月末回到空仓，下月按剩余金额定量。仅首月放入 1,000 USDT。网络文章集合及量化解释本身有事后挑选，历史滚动测试并非真正的样本外投资记录。

|同一份月初计划|期末 USDT|笔数|压力回撤|不计最佳五笔净额|
|---|---:|---:|---:|---:|
|标准 5 + 1 bp|1,004.98|226|5.21%|−40.56|
|只保留资金费|1,056.89|226|2.67%|+10.02|
|4.5 + 0 bp|1,013.07|226|4.44%|−32.10|
|5 + 7 bp|949.19|226|9.06%|−94.32|
|标准，等 10 秒|983.55|229|4.20%|−61.90|
|标准，等 120 秒|983.69|242|4.97%|−57.45|

2025-01 至 2026-11，23 个月中选 ETH 19 次、BTC 3 次、现金 1 次，9 个月净盈利。价格盈亏 +63.39，手续费 −48.30，成交差 −9.66，资金费净额 −0.45。标准年化 0.26%。同样按日做 30 与 90 天区块重抽，单条路径的描述性 95% 年化区间分别为 [−3.54%, +4.40%]、[−2.76%, +3.76%]，都跨零。不同费用下的价格盈亏也会因下单手数而变。

**排名能避开频繁亏费的账户。** 794 个合格的规则月里，次月重置后净赚的有 147 个。每月前五分之一的平均净额都高于后五分之一，但把月份等权后，前组每 1,000 USDT 平均仍亏 0.92，后组亏 56.88。两组过去半年交易笔数的月内中位数再取跨月中位数，分别为 37.5 和 1,596.5 次。

**事后诊断。** 同月同一合约两两比较，训练成绩靠前者的下月平均优势是 23.13 USDT。再要求训练笔数之比不超过 1.25，留下 425 对，每月先平均后，23 个月只有 12 个月保持方向，平均差变成 −0.33 USDT。配对可重复，不能把 425 对当成独立样本。交易笔数也不等于金额。这些证据与交易频率解释一致，尚未证明有稳定挑出方向优势的能力。

[事先选择](https://github.com/codersusu/ai-trade-lab/commit/384901505f1d559b96c61c2955c6138c6bc0fd2b) · [逐月账户](tables/choice_months.csv.gz) · [费用与速度](tables/choice_performance.csv) · [区间](tables/choice_bands.csv) · [笔数匹配](tables/choice_frequency.csv)

## 两条赚过钱的公开思路

### 趋势规则降低过回撤，持仓大多跨夜

Reddit 作者给出三小时 BTCUSD 均线趋势规则，75% 本金做多。我们用普通成交价、完整闭合 K 线、另等一分钟、入口最多参与实际分钟量的 1%、收取 10 bp 现货佣金和 1 bp 成交差，另按两份公告兑现 BTCUSDT 的免佣窗口。**收盘从下方穿过 EMA34** 时考虑入场，另需 EMA34 高于 EMA120 且收盘高于 EMA200。跌破大趋势或快慢线死叉卖出。表内每行从 1,000 USDT 重新开始，每次与 75% 买入持有比较。压力回撤按持仓中分钟低点计算。

|币安 BTC 现货区间|交易数|EMA 净收益|买住净收益|EMA 压力回撤|买住压力回撤|
|---|---:|---:|---:|---:|---:|
|2019-01-01 至 2026-07-08|86|+677.88%|+1,185.65%|36.13%|76.21%|
|2021-01-01 至 2026-11-30|63|+155.99%|+78.49%|34.69%|68.12%|
|2025-01-01 至 2026-11-30|20|−1.08%|−27.59%|12.57%|45.17%|
|原帖次日 2026-07-09 至 11-30|5|−6.02%|−3.72%|7.73%|29.85%|

[按公告调整后的现金账](tables/spot_promo.csv)与[逐笔费用](tables/spot_promo_ledger.csv.gz)显示，原帖区间的年化为 31.35%，[恒定费率](tables/spot.csv)为 31.19%。12 次成交免佣，直接节省约 33 USDT。后续复利和手数变化使终值从 7,709.43 提至 7,778.83。中位持仓 90 小时，79 笔超过 4 小时。按实际卖出时间分组，4 小时内卖出的 7 笔合计 −184.40 USDT。事后按持续时间分组不能推断定时平仓的结果。

作者的 127 笔、+1,843.98%、回撤 18.37% 未重现。按图表开盘近似并统一每边 10 bp，UTC 整点分组，币安 86 笔、Coinbase 91 笔、Bitstamp 88 笔、Bitfinex 92 笔。重排三小时起点也不能说明原帖差距。[三种起点与三个费率](tables/usd.csv)检验了数据源敏感性。BTCUSD 和 BTCUSDT、交易所费率、历史图表设置有差异，不能凭一个不匹配的结果推断作者造假。

### 哪些风险伴随网格的高年化

[动态网格预印本](https://arxiv.org/abs/2506.11921)有一段最高年化 60%–70% 的描述。论文用 Binance 的价格和 OKX 的 8 bp 假设。我们做了[固定本金改编](PLAN.md#动态现货网格--1151)，触到底格按论文保留原币，新网格只能花余款及已实现盈利。余额无法支持 12 份最低金额就停止开格。挂单至少等价格严格穿过且容量足够，每分钟最多一次。正利润单独保留、库存按后进先出配对是我们的补充假设。表中是**年化**及分钟压力回撤，后段在 2024 年 8 月另开账户。现货费用按上述公告，未用加杠杆或补款。

|币种与规则|2021-01 至 2024-07|该段压力回撤|该段平均持币敞口|2024-08 至 2026-11|
|---|---:|---:|---:|---:|
|BTC 每格 5%|+23.4%|74.7%|91.9%|−6.5%|
|BTC 每格 0.5%|+22.7%|77.4%|99.4%|−3.3%|
|BTC 全买|+25.2%|77.6%|100.0%|−3.7%|
|ETH 每格 5%|+41.0%|81.5%|98.4%|−21.9%|
|ETH 每格 0.5%|+51.4%|81.8%|99.8%|−24.6%|
|ETH 全买|+51.0%|81.9%|100.0%|−24.9%|

**ETH 快网格**在原区间赚 3,420.88 USDT，其中 4 小时内买入并卖出的配对净利润仅 3.91 USDT。1,308 天中有约 1,307 天带着跌破底格的库存。以后段重新启动为例，最终只剩 517.30 USDT。改用 8 bp、取消摩擦、要求整根走过限价三种处理，原区间年化分别为 51.42%、51.52%、51.38%。限制利润的是跨期方向风险，费率并非这里的主要矛盾。现货不借款仍可能深度回撤。详见[128 条路径](tables/dynamic_accounts.csv)、[库存与现金流水](tables/dynamic_ledger.csv.gz)及[日末权益](tables/dynamic_daily.csv.gz)。

## 过去真实存在的短线优势会衰减

[Shen、Urquhart 与 Wang](https://doi.org/10.1111/fire.12290)的规则在纽约尾盘看两个方向是否一致。取前次 17:00 至 09:30 的方向，要求 16:00 至 16:30 与它反向，16:30 至 17:00 顺第一个方向。按论文固定 UTC−5，用 [Bitstamp BTCUSD 半小时价格](tables/closing_spot.csv)重算，论文约 9.6 bp 的毛效应可近似重现。下表先不计成本和做空可行性，使用相邻时段的边界价格。1 bp 等于 0.01%。

|区间|有价事件|每次毛收益|30 日分块 95% 区间|按当地夏令时改钟后的每次毛收益|
|---|---:|---:|---:|---:|
|2013–20|1,404|+9.16 bp|[5.25, 13.53]|+3.27 bp|
|2021 至 2026 年 11 月|1,084|+1.91 bp|[−0.48, 4.29]|+0.06 bp|
|其中 2025 至 2026 年 11 月|359|+0.48 bp|[−2.31, 3.25]|+0.55 bp|

固定时区原样本的八个年度均为正。新旧时期相差 7.25 bp，5,000 次按日圆形分块重抽得到 30 日块下 95% 区间 [2.64, 12.02]，90 日块下 [2.54, 12.74]。改用实际纽约时钟，下降的区间跨零。对日历和时代敏感是这条案例最有用的信息。[完整统计](tables/closing_drift.csv)保留单信号、多头对照和时钟区别。

## 交易到底要付多少钱

1 bp 为成交额的 0.01%。用 1,000 USDT 中的 250 开仓，5 bp 手续费约 0.125 USDT，进出各一次约 0.25 USDT。按名义金额收取，使用大额合约会同比放大这笔支出。资金费另按实际持仓和结算时点计。本文的「无摩擦」保留资金费，若某项只统计价格变化，会标明毛收益。

|永续合约|普通吃单单边|挂单单边|来源与限制|
|---|---:|---:|---|
|Binance USDⓈ-M，USDT|5 bp|2 bp|[官方示例](https://www.binance.com/en/support/faq/detail/360033544231)，满足 BNB 支付条件时吃单 4.5 bp，另需持有 BNB|
|同平台 USDC 活动期|4 bp|0|[公告](https://www.binance.com/en/support/announcement/detail/03180947641b414ebcb9a6c407fe80e2)，按条件参加，不能套用到早年|
|Bybit USDT|5.5 bp|2 bp|[基础档](https://www.bybit.com/en/help-center/article/Trading-Fee-Structure/)，地区和产品有差别|
|Bitfinex USDt|0|0|按 [2025-12-17 公告](https://blog.bitfinex.com/products/bitfinex-introduces-zero-fee-trading/)及[说明](https://blog.bitfinex.com/products/zero-fees-qa/)研究 2026 年，仍需支付点差且有资金费|

未假定 VIP、推荐返佣、负费率、持平台币或特殊撮合资格。不同平台的准入、保证金和币种风险各异。只核实公开规则，未登录账户确认个人费率。

[2021 年 12 月费表](https://www.binance.com/en/support/announcement/detail/88ee9834fef947de96e01b77e888414e)明确普通用户 USDⓈ-M 吃单 4 bp，BNB 支付时为 3.6 bp。现行示例对应 5 和 4.5 bp。中间切换的确切日期未核实。统一用 5 bp 会高估部分早年交易成本，不能据此把 4 bp 延用到今天。另查 [2026 年 VIP 等级调整](https://www.binance.com/en/support/announcement/detail/4f379b9ab6314eff8fe02babfe255825)，合约 VIP 1 的 30 日量要求从 1,500 万等值降至 500 万，另有持币条件。BNB 折扣对照不计购入、持有平台币的代价。

[CCXT 在 2024-04-28 修订默认费率](https://github.com/ccxt/ccxt/pull/22319/files)，把币安线性合约吃单从 4 bp 改成 5 bp，挂单仍为 2 bp。该例的演示用的是沙盒。依赖回测库静态默认值，可能因版本不同直接改变结果。合并代码的日期不作为实际费率生效日。

### 旧费率或 BNB 折扣能翻盘吗

将以下单边成本用于**每一笔**，重新决定下一笔的规模。无论历史上哪天从 4 bp 调到 5 bp，统一低费率都能给出宽松的对照。受离散取整、仓位与交易路径影响，低费率情景不是每条路径的数学上界。

|USDT 佣金 + 成交差|2,160 天盈利数 / 58|最高年化|699 天盈利数 / 58|最高年化|
|---|---:|---:|---:|---:|
|5 + 1 bp|1|1.96%|4|0.68%|
|4.5 + 1 bp|1|2.33%|4|1.06%|
|4 + 1 bp|1|2.70%|5|1.42%|
|3.6 + 1 bp|1|3.00%|5|1.71%|
|4 + 0 bp|1|3.36%|5|1.87%|
|3.6 + 0 bp|2|3.66%|5|2.18%|

上述两段的最高者都是 ETH PIVOT_VW。最宽松的一行全期第二名 ETH EMP_HA 只剩 1,000.45，32 笔。近段由 5 + 1 放到 4 + 1 后刚转正的是 ETH ICHIMOKU，166 笔，1,000.69。另看周转，在这 58 个独立账户及上表原始、分段重开情景中，任意 **31 个连续 UTC 日期**的成交额最高约 44.31 万 USDT，覆盖任意滚动 30 天。按 2026 年公开 500 万门槛，最接近的单个账户也不足 9%。不把同一笔资本的备选回测相加申请 VIP。只比较交易量门槛，未核定个人资格。

[4 + 1 及其基准](tables/old_usdt.csv.gz) · [其他折扣路径与成交量](tables/discount_usdt.csv.gz) · [重算](old_usdt.py)

### 逐笔对照 USDC 合约的历史推广费率

按[公告时间表](PLAN.md#补上-usdc-合约折扣时间表--1246-utc)，单边吃单先后采用 4.5、1.7、5、4、2.75、4 bp。公开公告未确认优惠的 2024 年 7 月至 2025 年 3 月一段以 5 bp 处理。允许过渡延迟，按较高一档复核。每笔开平、分批平仓都按当时的费率扣，下一笔用新余额。USDC 独立估值，不含 USDT 换入换出成本。

|每组 58 个账户|按日期 + 1 bp|统一 5 + 1 bp|统一 1.7 + 1 bp|无佣金与成交差|按日期 + 7 bp|
|---|---:|---:|---:|---:|---:|
|2024-05-05 到 2025 年底，606 天盈利数|5|3|9|30|0|
|2026 年前 11 个月，334 天盈利数|7|7|10|38|3|
|连续 940 天盈利数|4|2|11|34|0|

- 连续 940 天，ETH 的 VW_TREND、NY_ORB、PIVOT_VW、EMP_HA 分别剩 1,043.34、1,003.68、1,002.67、1,001.32。**中间两条**在统一 5 bp 佣金时转亏。四条各自去掉最好五笔全部亏损。表现最好的 VW_TREND 年化 1.66%，压力回撤 3.62%，30 日区块的单项年化区间 [−1.51%, 5.01%]。该帖到 2026 年 9 月才公开，不能把整段盈利当作读者照做所得。58 个账户不存在对现金为正的联合下界。
- 在 940 天中，调价过渡时刻按较高者取，仍有 4 条盈利。让缺少确据的整段享有 1.7 bp，盈利数升到 5。换为 10 秒和 120 秒延迟，各有 5、4 个盈利。1.7 bp 持续全程是假想的优惠上界。
- 扩展至 2024-01-04 的 1,062 天，ETH NY_ORB 有 342 笔，统一 5 bp 佣金再加 1 bp 时亏 0.36%，按活动重算赚 **1.05%**，去掉最好五笔亏 36.10 USDC。该单个跨年例子说明，历史费率有时能改变盈亏符号，收益量级和持续性仍是另外两个问题。

[活动逐段](tables/promo_regimes.csv.gz) · [全部情景摘要](tables/promo_snapshot.csv) · [逐段重启与连续账户](tables/promo_performance.csv.gz) · [置信区间](tables/promo_uncertainty.csv)

### 盘口给出的下限

在 2026 年 1–11 月每月第一天，取三地共 66 个合约日的五档簿。按数据商接收时钟，在每分钟过 2 秒时用已知信息和不超过 5 秒的报价，各市场各自用 250 的预算向下取整到 0.001 币。只有三个市场都达到门槛、能按显示数量成交的时点才放在同一行比较。以下为相对各自中间价的单边平均成本，含佣金，单位 bp。

|方向|共同有效／尝试|币安 USDT|币安 USDC|Bitfinex|
|---|---:|---:|---:|---:|
|BTC 买|15,579 / 15,840|5.007|4.009|0.896|
|BTC 卖|15,582 / 15,840|5.007|4.009|0.886|
|ETH 买|15,195 / 15,840|5.024|4.029|2.384|
|ETH 卖|15,208 / 15,840|5.024|4.029|2.376|

[盘口明细](tables/depth_history.csv)及[分日统计](tables/depth_history_blocks.csv)显示，两个低费场所在 11 天里均更便宜。这个结果只给出**已经显示的价格和数量**。小单在 BTC、ETH 平静期的点差成本很低，原来每边合计 12 bp 偏高。遇到消息、停机或强平，送单途中可能撤单或跳价。主试验给币安 USDT 5 bp 佣金加 1 bp 额外成交差，12 bp 作为压力情景。盘口量减半、150 预算、交易所时钟及更严报价期限的结果均保留。首日样本无法重现每次策略触发的订单簿。

**收益目标需要多强的价格变化？** 若每次动用净值的 25%，每天都等额轮换一次、每次回报相同、全年 365 天复利，账户年化 50% 需要每笔名义金额赚净 44.46 bp，每天四次需要 11.11 bp。把双边约 12 bp 加回去，需要约 56.46 或 23.11 bp 的毛优势，尚未考虑资金费及收益波动。只有 100 次机会时，前一个目标对应每次净 162.52 bp。这个换算只用于量级判断。

### 价差套利的另一条腿

币安 USDT 与 Bitfinex USDt 各预存 500，不假定能即时跨所转账。用一半显示量、每腿 250 预算、3 bp 限价保护，价差达到 20 bp 才出手。先用每 2 秒一次的[历史账户回放](tables/pair_history_accounts.csv.gz)，11 天独立重启，BTC 7 次全是单边成交，修复后合计亏 1.66 USDT，ETH 5 次都没有成交。放到 10 bp 后，BTC 248 次尝试，196 次配成，合计亏 75.43，ETH 143 次尝试，54 次配成，合计亏 43.89。

再用**每次更新**寻找第一处足量价差，至少 60 秒无触发才算新事件。[81 次机会](tables/pair_micro_totals.csv)在同一组触发时刻，按交易所时钟假定只等 100 毫秒，40 次配成，36 次单腿，5 次落空。配成的持有 15 分钟，单腿再次等待同样时延后退出。合计毛利 8.14，佣金 16.96，每次成交另给 1 bp 合计 5.34，净亏 14.16。改成 500 毫秒或 2 秒，双腿配成数都是零。这些机会可能重叠，不能叠成账户年化。两地时钟不一定精确同步，换成数据商本地时钟的结果也在表内。

### 期现套保能收钱，但靠的是什么

[Hummingbot 的期现策略](https://hummingbot.org/strategies/v1-strategies/spot-perpetual-arbitrage/)以永续相对现货溢价 1% 入场为例。把已闭合分钟收盘当作报价线索，等一分钟、入场每腿给 5 bp 保护、未配平尽快撤出、最长持有 4 小时。2,160 天中 BTC 有 35 次信号、12 次至少一腿成交，只有 1 次配对，净亏 5.95 USDT。ETH 41 次信号、15 次成交，0 次配对，净亏 22.35。把退出线从代码默认 −0.1% 改成文档 +0.1%，仍亏损。前一次结算足以覆盖双边约 34 bp 开销才做 30 分钟套保，BTC 没有信号，ETH 两次合计净亏 1.20。

降低换手之后，**逐季做多现货、等币量做空永续**赚到钱。现货和合约初始分 350 与 650 USDT，单腿不超过总权益 25%，清仓前两个钱包不互补。按普通用户费率、现货指定免佣期和每边 1 bp 加价，2021 年初至 2026 年 11 月底数据如下。

|标的|季度配对|净收资金费|期末权益|全期年化|2025 年起重启年化|全期压力回撤|
|---|---:|---:|---:|---:|---:|---:|
|BTC|23|182.35|1,164.29|2.60%|0.52%|2.31%|
|ETH|24|245.70|1,225.75|3.50%|0.57%|4.90%|

[240 条账户路径](tables/carry_accounts.csv)与[逐腿成交](tables/carry_fills.csv.gz)给出按月换仓、费率筛选和压力对照。慢策略承担合约基差、保证金、资金费转负、停机和交易所风险。即便两腿最终抵消，期间也不能靠尚未卖出的现货救空仓。现货手续费按等值现金，实收币时还需要留出余量。

## 单独重估第一轮的费用

每条规则沿用第一轮信号与交易限制。根据公告近似恢复历史最低金额，另保留前次的门槛。按分钟成交量加权均价成交，无需再从分钟首价和均价中强制取不利端。这个假设适合拆成本，市价单不能保证恰好获得整分钟均价。每边 5 bp 即开一次和平一次合计约 10 bp，资金费始终另算。后段指 2025 年 1 月至 2026 年 11 月共 699 天。

|等到第几分钟|单边总摩擦|14 条中净盈利数|年化中位数|该格最高年化|
|---|---:|---:|---:|---:|
|1|0 bp|3|−3.97%|+31.03%|
|1|4.5 bp|0|−19.17%|−0.08%|
|1|5 bp|0|−20.60%|−0.72%|
|1|12 bp|0|−35.65%|−7.81%|
|2|5 bp|2|−20.49%|+1.13%|

降低成本或改变等待确实会翻转小幅盈亏。即便在[所有 4,536 条路径](tables/legacy.csv.gz)中事后选择非零费用下后段最漂亮的格子，原门槛、等七分钟、均价、每边 4.5 bp 的 DISLOC 为 +8.36%，但 2024 年 −5.56%。没有一条同一规则、同一执行设定在这两个阶段均为正且承担非零摩擦。这个结论限于这 14 条规则。[分组结果](tables/legacy_groups.csv)及[独立现金复核](tables/legacy_check.csv)可查。

## 数据精度能改变判断吗

**平常的 BTC、ETH 与极端日要分开看。** 在 2021–2026 年每年 3、7、11 月 15 日，核对 36 个合约日约 1.60 亿笔逐笔成交及 5,955 万笔聚合成交。正常抽样的 51,840 根分钟线，逐笔重建的开高低收和成交量与官方一致。聚合成交有 5,453 组跨过分钟边界，3,692 个开盘价和 10,025 个报价币成交额不一致，收盘价仍全对得上。每一刻钟加 2 秒共尝试 3,456 次，有 3,396 次两档都有价格，其中 351 次首笔价格不同，差超过 1 bp 的有 2 次。单独检查已知异常的 2021-01-12，BTC 确有一根收盘差 6.78 bp。见[记录配对](tables/raw_identity.csv)、[分钟核验](tables/raw_minutes.csv)与[整秒比较](tables/raw_seconds.csv)。

**扩至 2,160 天。** [BTC](sources/btc_aggregates.csv)和 [ETH](sources/eth_aggregates.csv) 的币安 USDT 永续共核对 171 份聚合成交档，84.81 GB，64.07 亿条，保留交易所校验值。每个合约有 3,110,400 个分钟位置。比较限于两边均有成交且聚合档没有顺序冲突的分钟。超过 1 bp 按绝对差计算。官方分钟线用于信号，执行另取下单生效后的首个成交价，不能假设成交在收盘价。若入场秒无成交则不进，退出逐秒重试。

|口径|可比分钟|开盘不同|开盘差超 1 bp|收盘不同|收盘差超 1 bp|仅官方有量|聚合冲突|
|---|---:|---:|---:|---:|---:|---:|---:|
|[BTC 全期](tables/btc_precision.csv)|3,095,550|201,251|988|20|16|11,603|2,880|
|[ETH 全期](tables/eth_precision.csv)|3,095,640|169,258|2,109|22|19|10,168|4,320|
|BTC 最近 699 日|1,006,495|43,794|16|5|4|28|0|
|ETH 最近 699 日|1,006,494|58,572|60|6|5|28|0|

2022 年 8–11 月有 BTC 八天、ETH 七天整日缺聚合成交，另有 BTC 两天、ETH 三天整日被冲突标记。原始执行路径会把缺档当作不能成交，可能错过入场或导致意外隔夜。仅看抽样日会低估这个风险。

**2025-10-10 的异常更大。** 读入山寨币清算样本时，碰到第一个极端日 AAVE 的成交档跳号。追加字母序紧邻的 ADA，分别重下非聚合、聚合的日包和月包。四对日包与月包在当天逐秒全部相同，交易所提供的 SHA-256 也都通过。下表是对分钟档的成交额差，负数表示成交档较少。

|合约|分钟档成交额|逐笔档|聚合档|逐笔编号跳号处|逐笔少报的首分钟 UTC|
|---|---:|---:|---:|---:|---:|
|AAVEUSDT|5.50 亿|−12.49%|−0.01743%|28,591|22:03|
|ADAUSDT|16.53 亿|−15.57%|−0.00004%|76,201|22:05|

两种数据可能有统计范围差异，单凭编号不能判定原因。逐笔文件在最极端的一分钟比分钟档少 94.78% 和 92.67%，足以改变成交量上限。下载校验能防传输损坏，无法证明交易所原始文件完整。这里仅有两个诊断案例，须看实际事件的进出秒，不能凭日成交额折扣去改写收益。见[八个源文件](sources/flash.csv)、[汇总](tables/flash.csv)及[逐分钟金额](tables/flash_volume.csv.gz)。

**标记价与无法交易的时段。** BTC、ETH 两种报价的研究区间中，标记价月档共缺 20,179 分钟，经日档补 20,160 分钟，公开历史接口再补 4 分钟，剩 15 分钟。只补原缺值。对已完成的 1,732 条 USDC 路径重跑，订单、期末余额和资金费全部相同，一条路径回撤变动约 0.00012 个百分点，三条最低保证金缓冲有变动。交易价格仍可用的缺标价分钟，只能用成交价辅助估值，可能低估极端标记价。见[补档来源](sources/mark_recovery.csv)、[覆盖](tables/mark_coverage.csv)和[重算差异](tables/mark_impact.csv)。

2021 年起两种现货共有 2,156 个缺失或非完整分钟，其中 2,154 个所在缺口的恢复时间与七次维护公告一致。日档与历史接口没有恢复合格交易分钟。停机期间不做成交。按季套保在两种现货各自 1,078 个缺失分钟都有持仓，ETH 另遇 11 个缺标价分钟。停机期间即使价格风险看起来小，也无法保证随时平仓。[缺口与公告核对](tables/spot_gaps.csv)。

### 能复算出高夏普，交易日也可能完全错位

[coderaashir 的说明](https://github.com/coderaashir/Crypto-Pairs-Trading/blob/efbd60357c250dfbf90620237a6da97973b6717f/README.md)报告三对加密货币的日线夏普。[交易脚本](https://github.com/coderaashir/Crypto-Pairs-Trading/blob/efbd60357c250dfbf90620237a6da97973b6717f/main.py)按时间升序请求 2015–2020 年 Bitfinex 日线，仅拼接返回的收盘价列。默认请求每币得到 120 行。BTC 和 LTC 首日都为 2015-01-02，ETH 从 2016-03-09 开始，XRP 从 2017-05-19 开始。每行代表的日期不同，无法同时成交这两条腿。

|原始配对|按行相差天数|按行训练夏普|按行测试夏普|共同日期训练|共同日期测试|
|---|---:|---:|---:|---:|---:|
|BTC / ETH|432|4.744124|1.158460|3.557915|1.620736|
|BTC / LTC|0|3.182864|−1.808723|3.182864|−1.808723|
|BTC / XRP|868|3.630110|2.060752|4.043754|−1.256911|

[逐请求清单](sources/spread_days.csv)与[复算表](tables/spread_audit.csv)显示，原先 6 个数字都精确复现到小数点后 6 位。按日对齐需要先明确请求足够多的记录，再取共同日期。沿用原先的 60 个训练日、下标 61 到 118 的 58 个测试日、仓位改变一次扣 0.001 及 √252 系数。BTC/ETH 的分数上升，BTC/XRP 变号，原来对齐的 BTC/LTC 不变。即使日期修好，选币脚本仍使用更晚的 2020 年数据，双腿同权按日收益相减，未提供足以建仓的真实账户。以上均是诊断分数，与 1,000 USDT 的净收益分开呈现。

[深度学习配对论文](https://doi.org/10.3389/fams.2026.1749337)明确未显式计入交易成本。[多重分形配对论文](https://doi.org/10.3390/fractalfract10080530)使用日价、每周换仓及每腿每次 0.1% 的摩擦。两篇各有启发，不能直接据此推断小时级配对收益。

### 六个配对账户有一条小幅赚钱

把上述规则改到小时级，另测 [lamres 的 XMR 和 NEO 极端分歧](https://github.com/lamres/pairs_trading_cryptocurrencies_strategy_catalyst/blob/3d73c797ff6befe44fed875053c64571636f1214/pairs_trading_cryptocurrencies_strategy_catalyst.py)和 [TradingView 的长短窗口偏离](https://www.tradingview.com/script/ubEBOMfJ-statistical-pairs-trading-indicator/)。各放 1,000 USDT，小时或 15 分钟信号后等一分钟，每腿不超过 25%，另受前一分钟成交额千分之一限制。单边佣金 5 bp，成交差 BTC、ETH 各 1 bp，其他 3 bp。当前分钟容量仅为近似，任一腿未成交或成交比例相差超过五个百分点便请求全平。包含实际持有期间资金费。

|2025 年 1 月至 2026 年 11 月|交易次数|期末 USDT|压力回撤|不计最佳五笔后的净损益|
|---|---:|---:|---:|---:|
|小时回归 BTC/ETH|620|742.90|26.63%|−278.08|
|小时回归 BTC/LTC|225|943.47|9.29%|−76.33|
|小时回归 BTC/XRP|543|767.92|24.54%|−250.55|
|BTC/ETH 长短窗口偏离|759|690.34|31.74%|−327.44|
|同上，取消相关性要求|963|626.59|37.97%|−398.55|
|XMR/NEO 极端分歧|23|1,002.95|2.50%|−0.05|

极端分歧规则在 2021–23、2024 独立重启也分别净赚 8.80 和 12.35 USDT。2,160 天连续执行 101 次赚 24.11，压力回撤 7.83%。最近 699 日的两腿累计成交额只有 1,801.80 USDT，23 次中有一次不平衡后退出。12 bp 压力情景仍赚 2.23，容量收紧到十分之一后赚 1.47。盈利有迹可循，但很小。六条共同按 30、90 天区块调整后，单边 p 值为 0.153、0.100，两种同时下界均低于零。不能放宽小币种流动性上限再按倍数外推。

[全部 240 条路径](tables/spread_performance.csv.gz) · [逐腿成交](tables/spread_fills.csv.gz) · [按日区块推断](tables/spread_bands.csv) · [质量核验](tables/spread_quality.csv)

## 同样的信号换一个低费市场

2026 年 1 月 1 日到 11 月 30 日共 334 天。每个交易场所用自己的成交、指标和资金费，BTC 与 ETH 各 21 条，独立从 1,000 开始。交易目标 25%，持仓不叠加，开仓下单量受上分钟成交额的千分之一限制，单秒最多占该秒成交额的 1%。触发后等 2 秒，主动成交按该秒首价再付 1 bp，资金费另计。报价币种不同，百分比以各自报价单位计。下表前三列是[只换佣金后重新定量的 378 条账户](tables/no_print_priced.csv.gz)。后面各列按场所原费率计算。

|市场|佣金 0 bp 盈利数|4 bp|5 bp|原费率下最好累计|上半年、7–11 月各自重启都盈利|剔除最好五笔仍盈利|
|---|---:|---:|---:|---|---:|---:|
|Binance USDT，5 bp|12|3|3|ETH NY_ORB +3.10%|1|0|
|Binance USDC，4 bp|15|3|3|ETH NY_ORB +4.70%|1|1|
|Bitfinex USDt，0 bp|22|16|15|BTC BB60 +0.83%|6|0|

每格分母 42。剔除最好五笔只从已实现损益中扣除这五笔，不重算后续下单量。Bitfinex 允许交易的秒数少，许多机会没有入场，仓位也小。[全部账户](tables/venue_performance.csv.gz)中普通日内主账户均按规则平清。ETH 的长期持有对照有 10 个情景在 6 月末没能清仓，不能当作已结清。[现金流水核对](tables/venue_accounting.csv.gz)保留失败行。原费率下 126 条中 28 条盈利；[30、90 日共同抽样](tables/uncertainty_venue.csv)都没有任何一条相对现金的同时下界高于零。ETH 的两个币安 NY_ORB 在 90 日设置下能超过每日固定时点买四小时的对照，30 日设置下无法确认。横向比较的资产和交易日高度重叠。

**纽约开盘区间突破。** [原讨论](https://www.reddit.com/r/algotrading/comments/1j9pxsr/)配合代码理解。取纽约证券交易所交易日的本地 09:30 首 15 分钟高低区间，接下来八根 15 分钟线从区间上沿或以下开、在上方收盘时做多。下沿止损，1.5 倍初始风险止盈，最多持有约 4 小时。[复算](tables/venue_snapshot.csv)中 ETH 两种币安合约分别交易 115 和 110 次，去掉最好五笔后剩余损益分别为 −11.19 USDT 和 +6.74 USDC。后者按起止兑换价折回约 1,044.54 USDT，未计换汇手续费及链上转移。其自身 30 日块区间为 −0.48% 到 +10.73%，同组 95% 下界 −4.21%。Bitfinex 只做成 10 笔，累计 +0.03%。把单笔的前后两个成交额上限一起取消会提高到 +4.30%，仍需真实可交易量验证。

**换到山寨币，开市效应是否还在。** [每天历史排名中的 34 个山寨位置](tables/open_peers_timeline.csv)只比较突破后的方向，统一持有 240 分钟，最多四个多头，各约 5%，延迟一分钟、按分钟均价及单边 8 bp。最近 699 天的 1,754 笔交易使 1,000 变为 858.30。把显性成本全部免去也只剩 979.73。与当时未突破的流动性近邻相比，年化相对净值高 5.29%，[30 日块区间](tables/open_peers_uncertainty.csv)从 −2.59% 到 +14.52%。不看突破、只按工作日 10:00 买入的对照期末 850.36，提前一小时的突破对照 784.92，推后一小时的对照 914.11。

周末同一纽约时间的[预设对照](tables/open_peers_performance.csv.gz)在该段赚 7.36%，783 笔，压力回撤 4.07%，单边 12 bp 后仍赚 4.40%。剔除最好五笔后净损益 −5.16。独立重启的 2021–23、2024 期末只有 986.35 和 995.73。全期 2,377 笔后 1,054.10，几何年化 +0.89%。不能用这段周末行情证明美股开盘效应。

### 盘口有量时，成交档会漏掉多少

固定币安 USDT 信号，同分钟同方向合并。用该市场上一分钟价格统一折算 250 的数量。取 11 个首日历史五档，按数据商接收时钟，保留 5 秒以内的报价，显示量减半，过 2 秒进场，一小时后同场所退出。下表为三个市场都能按显示量完成的同一批机会，含各自资金费、双边佣金及五档成交价，无额外冲击费。以进场金额计算，单位为 bp。

|资产|共同配对数 / 总触发|USDT 净额|USDC 净额|Bitfinex 净额|Bitfinex 相比 USDT 改善|
|---|---:|---:|---:|---:|---:|
|BTC|612 / 660|−10.07|−8.06|−2.03|8.04|
|ETH|520 / 593|−8.43|−6.42|−3.47|4.96|

两个低费市场在 11 天中的每一天都比 USDT 好。[明细](tables/venue_depth_signals.csv.gz)的 gross_bp 已用买卖报价成交，计算净额时不可再次扣除全额 friction_bp。[全年成交档配对](tables/venue_common.csv.gz)中，能同时找到三个市场进出记录的时间更少。成交额上限按各场所自身数据重算。这两张表的交易存在重叠，均不能年化。

再回到[当地信号](tables/no_print_comparison.csv.gz)，用交易所时钟检查下单当秒没有成交记录的子集。Bitfinex BTC 当天内能看到一小时后退出的 384 次里，371 次能按五档半量配对，净均值 −0.93 bp，按日抽样区间 [−4.17, +2.97]。ETH 为 442 / 465 次、−8.06 bp，区间 [−13.75, −3.32]。是否有当秒成交只作事后归类。用没有成交记录推断没有对手盘会低估可交易性。

**退出延迟也会改变风险。** [单秒成交额约束模型](tables/exit_delays.csv)中，从开始全面平仓到完成多等超过一分钟的 ETH 交易，Bitfinex 为 189 / 579，USDC 为 5 / 10,013，USDT 为 0 / 13,340。实盘不能直接套用这组等待时间。即使在 USDT，ETH 未分批止损的最坏平均成交价也比止损位差约 103 bp。2026 年 3 月 25 日 Bitfinex [临时延长维护](https://bitfinex.statuspage.io/incidents/j61mr1l2844v)，此前公告停机起点 08:00，22:15 通知 22:25 恢复交易。之间有 6 个 BTC 成交秒和 7 个 ETH 成交秒。[逐笔检查](tables/halt.csv)没有日内方向策略在该窗口内成交或持仓。ETH 长持对照和双边报价各有一笔暴露，双边报价的退出请求未在停机段成交。

## 挂单究竟省多少

[71 个首日](sources/maker_flows.csv.gz)分别观察 BTC、ETH 与当时流动性排第 6、18、36 的合约。每分钟双向独立试算，0.9 秒按已经发布的最优价挂在自己一边，2 秒到达，越过对手价则拒绝。严格模型只承认之后 60 秒内实际穿价的相应主动方向成交量，按手数取整，保留部分成交。较宽模型允许前方可见队列耗尽后的同价成交，不凭空扣减撤单。到期未成交量尝试按届时对手价追回。仅双方的价格与数量都能比较时，计算直接吃单和先挂后追的单边成本之差。用 2/5 bp 佣金，未计额外冲击及撤单回报时间。

每次预算 150 USDT，使用全部最优档显示量。完整成交率以通过报价时效和最小额筛选的订单为分母，包含被拒和未成交。区间按连续三个样本月成组重抽。最后一列单列没有完全挂成、需补量的配对机会，负值表示追单更贵。

|合约|到场拒绝|完整成交|两种方式可比较|平均节省 bp [95% 区间]|需追单时节省 bp|
|---|---:|---:|---:|---:|---:|
|BTC|22.7%|55.1%|98.8%|1.04 [1.00, 1.08]|−1.78|
|ETH|25.4%|56.6%|97.1%|1.11 [1.07, 1.14]|−2.03|
|第 6 名|24.2%|56.4%|89.2%|1.23 [1.16, 1.30]|−3.46|
|第 18 名|21.0%|55.9%|83.3%|1.29 [1.16, 1.45]|−4.41|
|第 36 名|15.3%|52.0%|79.2%|1.26 [1.10, 1.46]|−4.17|

[逐日结果](tables/maker_days.csv.gz)及[全量与半量比较](tables/maker.csv)显示，BTC 挂成至少一部分的机会中，到撤单时中间价向不利方向移动约 1.46 bp；成功挂出但完全没成交时，却向有利方向移动约 3.90 bp。ETH 约为 −1.59 和 +5.49 bp。这是追单代价和逆向选择的直接线索。[缺失敏感性](tables/maker_bounds.csv)显示，第 36 名未能双边配对的样本若平均比直接吃单贵 4.82 bp，就足以抵消已观察到的节省。该假设不等于给无报价的订单强行定价。月首日未必代表所有日期，全天双向试单也不能代替真实策略的条件成交率。

## 公开强平快照与时间

[历史样本](tables/snapshot_history.csv)取同样的 355 个合约日。只用已收到的金额至少一万 USDT 的单条强平快照，同币需静默超过一分钟。卖方被平后买，买方被平后卖。BTC、ETH 每次预算 250，山寨币 50，等收到后再过 500 毫秒，向上取整到下一可观察秒，按不超过两秒的最优档、半数数量检查两边。实际等待还包括从成交到发布、记录和取整。15 分钟后反向平仓，避开可能的结算边界。事件可能重叠，只计每次收益。金额不足、报价缺失或量不足不视为成功套利。

|资产|配对 / 触发|中间价方向变化 bp|进出报价毛收益 bp|扣两次 5 bp 后|按日重抽区间 bp|
|---|---:|---:|---:|---:|---:|
|BTC|3,862 / 4,079|+0.67|+0.62|−9.38|[−10.82, −7.86]|
|ETH|2,411 / 2,644|−0.39|−0.45|−10.45|[−12.88, −8.24]|
|三组山寨币|501 / 574|+10.60|+9.30|−0.70|[−12.11, +12.42]|

山寨币有可解释的毛反转，费后区间跨零。等 100 毫秒为 −0.72，等 2 秒为 +2.32，等 60 秒为 −4.18 bp。改用 2 秒后可配对数增为 514。只看两个时钟都有报价的同一批事件，2 秒相对 500 毫秒改善约 1.17 bp。按成交时刻直接观察会用到当时尚未收到的消息，标为 infeasible 的行仅供查错。

## 数据归属与边界

- 公开行情与费率来自 Binance、Bybit、Bitfinex、Bitstamp、Coinbase 及 Tardis 等。[数据清单](sources/)列字段、时间范围或下载地址。现场观察使用公开行情连接，未提交订单、接入交易账户或读取私有持仓。代码与数据处理在独立日内目录，保持日频冻结配置不变。
- 公开链上成交、清算与账户快照归属 [Hydromancer](https://hydromancer.xyz)，*Reservoir: Hyperliquid historical market data*，[说明](https://hydromancer.xyz/docs/reservoir)及[固定版本](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir/tree/07a48ec02af27c28c2927c880fed2dde40cf29c9)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅保留汇总统计、数据出处、核算和检验代码。本地对交易双方分别归集、去标识化、按月衔接，另对照强平专档。单个地址可对应多人，一人也可有多个地址，合约盈亏不等于持有人全部资产表现。
- 历史费率与小时参考数据由 **[Ironflow (ironflow.sh)](https://ironflow.sh)** 提供，[费率](https://huggingface.co/datasets/ironflow/hyperliquid-funding/tree/a3895200ebb85eeff92b1ffa8a00d9376844daae)与[小时快照](https://huggingface.co/datasets/ironflow/hyperliquid-open-interest/tree/062e78c347b472605d454c95c1b46ef48ef01a2b)采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，商用须另行获权。这里仅用于非商业历史研究，筛选两币、按支付时点对齐，标出预言机价的缺失和替代。另用 [ProbioticFarmer 分钟上下文](https://huggingface.co/datasets/ProbioticFarmer/hyperliquid-augmented-copytrading/tree/064bc5ea76a6f0db8dd5c2b66f598e925857784d)和交易所公开价格。许可与商用条件不能由本仓库其他代码的许可替代。

## 如何自行核对

在分支的 `research/intraday/community/` 内操作。最轻量的一步只需要 Python 3.12 标准库。校验不连接网络，不需要账户、行情缓存或原始地址。完整校验还会逐项重算已发布的现金、成交、持仓、筛选和会计恒等式。文件摘要只能验证文件，不能证明原始行情没有误差。

```bash
python3 -I verify.py --hash
python3 -I verify.py
python3 -I report.py --check
```

<details>
<summary>从公开档案重算的环境、顺序及限制</summary>

请在单独的干净副本中执行。以下为复算入口，**会覆盖该副本的输出**。使用 Linux、Python 3.12.14、g++ 14.2、unzip 和 gzip。安装 [固定依赖](requirements.txt)，执行 `python3 -m unittest -q`。上级研究的[重建程序](../rebuild.py)提供日历、合约过滤、行情面板和第一轮缓存。本轮按需临时解压，重新下载涉及数百 GB 传输，耗时依赖源站、内存及 CPU。只查数值可直接使用 [tables](tables/)。想核查某一段可先查 [sources](sources/) 中的日期、版本和摘要。上游修订、下线或限流时保留差异，不能把失败记录当作零。

**主组。** 公共分钟线、标记、资金费、持仓量及逐秒聚合成交。按冻结档清单取数，包含 ETH 2025 年 9 月用的 30 份日档。若按机器剩余空间自动选月档和日档，可能得到不同结果。 `pinned_tape.py` 会拒绝不同指纹。原实验以历史段先行，决策封存后才打开十二月。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 public_data.py history
python3 pinned_tape.py history --download
python3 usdc_data.py
python3 orb_data.py
python3 mark_recovery.py
for asset in BTCUSDT ETHUSDT
do
  python3 research.py history --symbol "$asset"
  python3 channel_replay.py history --symbol "$asset"
done
python3 uncertainty.py primary extended joint
python3 strategy_index.py
python3 old_usdt.py
python3 pivot_charts.py BTCUSDT ETHUSDT combine
python3 stake.py BTCUSDT ETHUSDT combine
python3 choice_replay.py history
python3 choice_checks.py
python3 repair_data.py
python3 repair_replay.py BTCUSDT ETHUSDT combine
python3 public_data.py december
python3 pinned_tape.py december --download
for asset in BTCUSDT ETHUSDT
do
  python3 research.py december --symbol "$asset"
  python3 channel_replay.py december --symbol "$asset"
done
python3 choice_replay.py december
```

**补充实验。** 各行按列出的顺序给出研究脚本。命令均以 `python3` 启动，多个命令分行列示。USDT 的几组计算也可使用 [batch_usdt.py](batch_usdt.py)在内存中共享同一份秒档，每组前后核对未被改动。若包含修订档，仅允许作为最后一组。

```bash
python3 legacy.py
python3 spot.py history
python3 spot.py december
python3 spot_fees.py
python3 spot_gaps.py
python3 usd_check.py
python3 dynamic.py
python3 carry.py
python3 raw_check.py
python3 flash_check.py
python3 altcoins.py generate
python3 altcoins.py replay
python3 uncertainty.py alts
python3 open_peers.py

python3 bfarchive.py bars tape state
python3 venues.py replay
python3 venues.py combine
python3 venues.py matched
python3 venue_snapshot.py USDC Bitfinex USDT
python3 uncertainty.py venue
python3 outages.py
python3 depth_history.py
python3 comparison.py history
python3 venue_quotes.py
python3 no_print.py
python3 pair_data.py
python3 pair_replay.py history
python3 pair_micro.py
python3 bybit_data.py filters fund m1 mark1
python3 pivot_evidence.py accounts events
python3 bybit_trades.py
for venue in USDC USDT Bybit combine
do
  python3 orb_replay.py "$venue"
done
python3 orb_snapshot.py USDC USDT Bybit
python3 orb_diagnostics.py
python3 gap_overlap.py
python3 promo_data.py oi tape
python3 promo_replay.py BTC ETH combine

python3 queue_data.py
python3 quotes.py um td rank
python3 maker.py
python3 maker_bounds.py
python3 book_evidence.py
python3 order_quality.py
python3 touch_replay.py
python3 snapshots.py history
python3 post_replay.py BTCUSDC ETHUSDC BTCUSDT ETHUSDT combine
python3 through_data.py
python3 through_replay.py
python3 level_replay.py BTCUSDC ETHUSDC BTCUSDT ETHUSDT combine
for venue in USDC USDT Bitfinex combine
do
  python3 grid_replay.py "$venue"
done
python3 grid_snapshot.py USDC USDT Bitfinex
python3 grid_books.py

python3 spread_data.py bitfinex futures
python3 spread_audit.py
python3 spread_replay.py
python3 close_data.py
python3 closing.py spot
python3 close_drift.py
python3 closing.py USDC
python3 closing.py USDT
python3 clock_data.py
python3 clock_replay.py

python3 public_fills.py
python3 public_risk.py --download
python3 fill_collect.py
python3 public_risk.py
python3 fill_tables.py
python3 fill_persistence.py
python3 role_cost.py
python3 fill_half.py
python3 fill_follow.py
python3 cascade_data.py
python3 cascade_alt.py
python3 cascade_replay.py BTC
python3 cascade_replay.py ETH
python3 cascade_replay.py combine
python3 cascade_first.py
python3 first_data.py
python3 first_raw.py data
python3 first_replay.py majors
python3 first_replay.py alts
python3 first_replay.py combine
python3 first_raw.py report
```

**无法事后下载的部分。** [现场行情](forward.py)与[同步跨平台行情](pulse.py)来自当时的云端接收，交易所不会保存这台机器的到达时间。原始流未入库。只有保留本机缓存时才可按下列顺序重算。换时段观察将产生另一份样本。研究期间的临时对照、网页存档和未公开的个人级别中间表同样没有入库。代码提供了规则、汇总输出及检查方式，新下载不保证文件逐字节相同。

```bash
python3 comparison.py field
python3 pair_replay.py field
python3 field.py
python3 live_rebuild.py
python3 live_timing.py
python3 snapshots.py field
python3 observed_replay.py
python3 -I report.py
```

</details>
