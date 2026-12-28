# AI Trade Lab

以可复算的加密资产历史模拟，研究小账户的收益、风险和交易可行性。仅研究，不连接账户。收益以 USDT 计，不代表未来表现。

- [研究记录](RESEARCH.md) 汇总各轮结论、失败原因与待验证的问题。
- [实验方法](METHODS.md) 记录选币、成本、风控和复算方法。
- engine 存放核心计算程序，research 放独立的专题实验。行情快照和大体积流水不进版本库。

## 第七轮结论

**100 USDT 的历史测试未能验证年化 50%–100% 可稳定实现，暂不进入实盘。** 截至 2026 年 12 月 26 日，主池 33 个方案乘三档本金共 99 组，无一同时通过收益、极端风险和交易摩擦筛选。另测的成熟池有一组通过日线基础筛选，按小时模拟成交后全段年化降至 47.52%。

- **动态分配。** 从 2025 年开始重启，经理按周给八项策略评分，年化 35.72%，固定版 7.55%，独立订单流 65.94%。经理有 81 周将预算分给其他策略。每次从同一账户出发逐周对照，只有 34 周胜过继续用核心。
- **简单规则。** 主池订单流配合广度开关，2021 年起连续年化 61.36%，最大日末回撤 18.74%。把起点逐日移动，1,467 个 720 日账户年化中位数为 48.79%。从 2025 年重启年化 54.60%，剔除上一轮确定的四个高贡献币后为 23.09%。
- **数据和执行。** 重核日线、小时、分钟、成交明细与资金费。按来源证据修正可确认的问题，列出剩余争议和敏感性。小账户有最低单和现货零头，多空组合未必建得起来。同时挤空仍可能触及模拟维保线。把单币空头目标限到可用净值的 5% 能改善部分压力表现，也会造成新账户无法建空。

[第七轮研究](RESEARCH.md#第七轮) · [账户审阅表](results/round7/review.csv) · [全部筛选](results/round7/decision.csv) · [换池对照](results/round7/pool_screens.csv) · [数据审计](results/round7/quality.json) · [方法与复算](METHODS.md#第七轮复算索引)

## 第六轮记录

**暂不进入实盘。** 起点为 100 USDT 的四项主方案均未达到预设条件。修正六个千倍合约的现货匹配后，一项探索性方案的连续年化达 61.46%，日末最大回撤 18.74%。把起点逐日移动，720 日持有期的年化中位数为 49.51%。换池和资金费压力测试显示收益仍较脆弱。

- [研究记录](RESEARCH.md#第六轮) 对照第五轮，说明空头分散、资金费收入和市场广度的作用。
- [审阅表](results/round6/decision.csv) 同时列出三档本金、原始结果与单位修正、滚动起点、小时成交和极端冲击。
- [小时成交](research/hourly6/summary.csv)、[资金费压力](research/audit6/funding_cases.csv) 和 [跨交易所剔除试验](research/venue6/pair_tail.csv) 可单独核对。
- [研究约定](METHODS.md#第六轮--研究前的约定) 和 [复算说明](METHODS.md#第六轮复算索引) 解释版本、数据和限制。每轮结论保留当时口径。

## 复算

Linux、Python 3.12、支持 C++17 的 g++。公开仓库含程序、实验配置、衍生结果和来源索引，可直接检查第七轮结果并生成交互图。

```bash
python3 -m pip install -r requirements.txt
python3 engine/seven/check_engine.py
python3 engine/seven/verify.py
python3 engine/seven/audit_margin.py --check
python3 engine/seven/guard_check.py --check
python3 engine/seven/chart.py
```

用浏览器打开 `results/round7/manager.html`，切换本金和起始日期，可查看累计净值、回撤和每周预算。表中年化和回撤用小数，金额为 USDT。三个区间都从给定本金独立开仓。

要重建交易和账本，解压**第七轮离线包**，进入 ai-trade-lab，安装相同依赖。在可写副本中执行 `bash reproduce7.sh`。脚本先核对 114 个输入文件，结果会写回本地。复算不需要交易所密钥。离线包保留用于重算的输入和审计汇总，未包含全部原始逐笔档案。

### 以前各轮

公开仓库中的第六轮检查和交互图仍可通过下列命令运行。浏览器中打开 `results/round6/cohorts.html`。

```bash
python3 engine/verify.py
python3 engine/decision6.py
python3 engine/chart6.py
```

若要完整重算以前各轮，使用对应的旧离线包，在可写副本中执行 `bash reproduce6.sh` 或 `bash reproduce.sh`。第六轮旧包包含第五轮冻结文件。

## 第五轮旧包复核

在 results/scenarios.csv 中 baseline 为纯订单流，winner 为开发期选出的分侧方案，dynamic 为广度开关，fixed 为固定分配，rotate 为多状态分配。whole 表示连续，late 表示 2025 年开始重置。

可以用原有第二轮和第四轮的压缩包复核核心策略。解压出 crypto2 和 crypto4 后，运行 `python3 engine/replay5.py /路径/crypto2 /路径/crypto4 /路径/replay5-lab`，使用尚不存在的目标目录。进入新目录运行 `python3 replay5.py`。脚本只建立本地精简仓库，不会推送。

**复核已通过。** 用第二轮和第四轮的交付压缩包独立还原数据，运行上述精简脚本。81 组的末值、年化收益和最大回撤与第五轮引擎全部一致。其中 63 组直接核对主表数据，另 18 组按单空 14% 的固定和动态分配在第五轮引擎单独补算。该脚本会检查六个 100 USDT 连续账户末值，偏差达到 0.02 USDT 即报错。它只复核核心策略，不含完整的 1,370 项筛选、专题实验或原始提交历史。
