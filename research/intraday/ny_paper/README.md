# NY8　纽约开盘模拟

[冻结协议](PROTOCOL.md) · [参数](freeze.json) · [研究依据](https://github.com/codersusu/ai-trade-lab/tree/4ca7a9a/research/intraday/ny_pool) · [规则冻结提交](https://github.com/codersusu/ai-trade-lab/commit/1f934bb)

从 2026-12-30 起前瞻观察主币优先、空仓日补单的八小时规则。只使用 Binance USD-M 公开行情。三个模拟账户各从 1,000 USDT 开始，平行比较，余额不能相加。每次最多以各自权益的 60% 和信号收盘价计算目标数量，向下取整。日内系统与日频系统各有自己的代码、运行进程、数据目录和账本。没有实盘模式、下单接口、账户密钥或消息推送。

想弄清的是历史回放对**成交量**和**付出成本**的估计分别偏到哪里。原研究中，同一选币规则按分钟上限和同向逐笔上限计算的复利年化分别为 28.31% 和 48.36%。两条曲线都是历史估计，规则经过事后选择。真实报价可核查的共同窗口里两者均亏损。前瞻观察不据此制定收益目标或调参。

## 怎样读报告

| 名称 | 用途 | 数量和价格 | 每次费用 |
|---|---|---|---|
| BOOK 盘口 | 主要观察 | 委托时可见 20 档定限价，250 毫秒后逐档模拟立即成交并取消剩余量 | 5 bp，点差和跨档已在价格中 |
| MINUTE 分钟 | 历史主检 | 前一分钟及本分钟总量各 0.1% 限制，本分钟成交量加权均价 | 5 + 3 bp |
| FLOW 同向逐笔 | 历史敏感性 | 前分钟总量 1% 限制，首分钟 500 毫秒起取同向主动成交量的 1%，尾笔按需分割 | 5 + 3 bp |

- 每个账户按自己的现金重新定仓。**同量比较**另以 BOOK 的每次意向委托重算两个对照，排除复利路径的影响。BOOK 成交比例为实际模拟手数除以取整后的意向手数，未成交余量不产生虚构损失。另列两次观察中较小的一档可见量，在原对手第一档限价内的诊断。若主币入选，时间许可时另采一个达标补单的 600 USDT 入场影子样本，不进入账户。
- 把每一边的成交价减去委托时中价，乘买卖方向并加每单位的费用，再除以同一中价换算 bp。正值表示付出成本。这个数包含等待和比较窗口内的价格移动，不能全部解释成点差或手续费。资金费另按实际数量、公布费率和结算标记价逐笔核算。1 bp 等于 0.01%。
- 只以已结算日归纳。任一次正式盘口委托无法核量，当天不进入配对统计，缺口仍在逐日账。有效的零成交保留。成本比较限三方都有成交价的委托。先在同一日、同一阶段平均各次绝对误差，再平均开仓与退出，最后按日等权。分别显示主币、补单、开仓、退出、可比天数与两个对照确有区别的天数。每项达到 30 个配对日且假设有差别后才标注样本内误差更小者。30 天是第一次复核门槛，不能据此推断长期盈利。
- 5 bp 为假设吃单佣金。实际费率、真实成交、撤单竞速、隐藏量、请求被拒及模拟模型对市场的反作用均无法由公开簿证明。固定的 250 毫秒是假设请求时延，接收行情的实测延迟另计。新机房可能改变结果，迁移时间必须记录。

## 时序和数据质量

纽约时间周一至五运行，含美股休市日。按 IANA 时区自动切换夏令时。约 09:15 开始准备，10:00 读取已确认收盘的信号，10:01:00.500 观察入场，18:01:00.500 首次退出。退出未成交的余量逐分钟重试。账户出现 5% 保护线、权益穿零或关键风险证据缺失时，下一日停止新增风险。穿零后余额按零停止，留存后续反事实价格便于审计。

| 资料 | 检查和限制 |
|---|---|
| 合约和名单 | 每日保存 exchangeInfo、D−2 截止的日线和上榜候选的资金费记录。用上市时间隔离同名合约。委托前复核合约状态、到期日、步长、价格和数量限制。突发退市公告可能先于接口更新，未声称覆盖所有公告。 |
| 信号 | 35 分钟必须齐全。等最后一根收盘至少 10 秒，再用 REST 和推送的已收盘标记交叉核对。缺推送时取两次一致的 REST 数据。24 小时范围与开盘数据重叠部分也须一致。数据迟到不追单。 |
| 盘口 | 使用 WebSocket 局部深度 20 档、100 毫秒档位。保存撮合、推送、接收、指令和模拟到达时钟，保留前后快照与序号链。超过时效或断线记缺测，永不拿日后深度补单。 |
| 成交 | 两个对照只在分钟结束后重算。聚合成交按交易所交易时间戳归属，交叉核对实时与 REST 编号、价格、数量、方向及分钟总量。逐笔跨分钟聚合可能与分钟线不一致，差额写入核验记录。 |
| 风险 | 持仓期间记录每秒标记价，断流时尝试公开快照。退出后复查完整持仓分钟的高低价。记录长间隔与资金费待核。不能重建交易所逐档维持保证金、极端跳价及强制减仓。 |
| 预热 | 预热包只含截至 2026-12-25 的 40 个工作日在池记录和信号变化。初次准备的 12 月 28 日、29 日只预热，不记为正式交易。较晚启动时回填历史预热名单受当前合约目录限制。后续须保留原始状态卷。 |

公开接口说明见 [合约目录](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data#exchange-information)、[局部深度](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/public#partial-book-depth-streams)、[聚合成交](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data#compressed-aggregate-trades-list) 和 [历史资金费](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data#get-funding-rate-history)。

## 运行和复核

在本目录、Linux、Python 3.12 和可用系统时区库下运行。只需要 requirements.txt 中的两个运行时包。单元测试和复核均不联网。audit_seed.py 另需同分支的 ny_pool 研究资料。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c frozen.sha256
python -m unittest -q
python audit_seed.py
python service.py probe --seconds 60 --symbols BTCUSDT ETHUSDT
```

首次启动时选择独立的本地目录。生产迁移应先还原检查点。不能在新机器另开同名模拟并将两份历史混算。

```sh
export NY8_HOME="$HOME/ny8-state"
python -u paper.py --once
```

一次运行等到当前或下一个有效交易日完成。中断后用同一目录重启。现场记录按键只写一次，附 SHA-256 校验并同步落盘。进程锁防止同卷双写。心跳、临时分钟缓存、实时净值可替换。校验和能发现意外变更，不能证明记录来自不可伪造的交易所回执。

```sh
python service.py health
python verify.py --state "$NY8_HOME"
python report.py --state "$NY8_HOME" --out "$HOME/ny8-report"
```

health 适用于运行中的进程。verify 从冻结输入重建排名、信号、盘口、两个对照、账本和已完成的风险核验。report 输出可断网浏览的 ny8.html、同量逐笔表 ny8.csv 和完整汇总 ny8.json。快照生成后不会自动刷新。未结算日的权益识别为暂估，资金费待核另列。

## 部署建议，尚未部署

**首选在同一 Railway 工作区单设项目。** 初期仅一个常驻进程、单副本、独立持久卷，没有公网域名、第二套数据库、通知或共享环境变量。启动前在目标区域验证公开行情可用、时钟、收盘确认和延迟。固定发行提交，显式发布，不跟随研究分支的每次改动。持仓或采样窗口不做例行发布。不能保证附卷服务重启期间没有中断。

| 做法 | 适用情形 | 代价 |
|---|---|---|
| 单独项目、独立卷 | 优先保证两项实验互不影响 | 跨项目没有直连私网。先看离线报告，以后再定只读汇总路径 |
| 原项目增加独立服务和独立卷 | 近期必须共用原看板 | 可经同环境私网只读汇总。需隔离发布、重启、配置和运维权限 |
| 并入原进程或共用写库 | 能少建少量资源 | 日频可补算，秒级盘口无法补采。共同发布、锁和故障会污染样本，不推荐 |

两个独立服务方案的资源相同，通常用量成本相近。按 [Railway 计价](https://docs.railway.com/pricing/plans) 估算，持续占用 0.1 GB 内存、0.01 vCPU 和 1 GB 存储，约 1.35 美元/月，另计出网和备份。实际账单还取决于工作区已含额度及其他用量。独立项目仍共享工作区账单和额度。参考 [私网边界](https://docs.railway.com/networking/private-networking/how-it-works)、[附卷限制](https://docs.railway.com/volumes/reference) 和 [备份](https://docs.railway.com/volumes/backups)。

### 迁移与恢复

只在完成结算、原进程已停且确认无持仓时交接。导出文件要留一份在原卷以外，迁移前后记录文件摘要、时间、代码版本和机房。旧进程保持停止，同卷锁无法阻止两台机器各写一份。不能把检查点交接等同于自动备份。

```sh
python checkpoint.py save --state "$NY8_HOME" --file "$HOME/ny8-flat.zip"
sha256sum "$HOME/ny8-flat.zip"
# 新机器使用同一发行版本，在挂载卷下还原到尚不存在的子目录
python checkpoint.py restore --state /data/ny8 --file "$HOME/ny8-flat.zip"
python verify.py --state /data/ny8
# 仅在完成部署决策和移交后使用常驻入口
NY8_HOME=/data/ny8 python -u service.py resume
```

常驻入口要求原始实验身份和首次启动记录。卷为空时拒绝从 1,000 重新起跑。预演、检查与报告不使用日频数据、数据库或密钥。不会自动创建任何云资源。
