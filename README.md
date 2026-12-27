# AI Trade Lab

以可复算的加密资产历史模拟，研究小账户的收益、风险和交易可行性。仅研究，不连接账户。收益以 USDT 计，不代表未来表现。

- [研究记录](RESEARCH.md) 汇总各轮结论、失败原因与待验证的问题。
- [实验方法](METHODS.md) 记录选币、成本、风控和复算方法。
- engine 存放核心计算程序，research 放独立的专题实验。行情快照和大体积流水不进版本库。

## 第六轮进度

**暂不进入实盘。** 起点为 100 USDT 的四项主方案均未达到预设条件。修正六个千倍合约的现货匹配后，一项探索性方案的连续年化达 61.46%，日末最大回撤 18.74%。把起点逐日移动，720 日持有期的年化中位数为 49.51%。换池和资金费压力测试显示收益仍较脆弱。

- [研究记录](RESEARCH.md#第六轮) 对照第五轮，说明空头分散、资金费收入和市场广度的作用。
- [审阅表](results/round6/decision.csv) 同时列出三档本金、原始结果与单位修正、滚动起点、小时成交和极端冲击。
- [小时成交](research/hourly6/summary.csv)、[资金费压力](research/audit6/funding_cases.csv) 和 [跨交易所剔除试验](research/venue6/pair_tail.csv) 可单独核对。
- [研究约定](METHODS.md#第六轮--研究前的约定) 和 [复算说明](METHODS.md#第六轮复算索引) 解释版本、数据和限制。每轮结论保留当时口径。

## 复算

Linux、Python 3.12、支持 C++17 的 g++。Git 仓库保留程序、实验配置、衍生结果和来源索引。公开仓库可以直接检查汇总表并生成本地交互图。

```bash
python3 -m pip install -r requirements.txt
python3 engine/verify.py
python3 engine/decision6.py
python3 engine/chart6.py
```

用浏览器打开 `results/round6/cohorts.html`，可切换策略、资金和单位映射。金额为 USDT，年化和回撤字段按小数存储。所有账户都从指定本金独立开始，经理只分配多空、现货和现金预算。

完整重算需要另附的离线包，包含主目录的 inputs、各专题所需的冻结行情和其余本地结果。解压进入 ai-trade-lab，安装相同依赖。建议在副本中执行以下任一命令，结果会写回对应的目录。第六轮可直接使用包内第五轮冻结文件。两个脚本都不连接交易账户。

```bash
bash reproduce6.sh   # 第六轮
bash reproduce.sh    # 第五轮
```

## 第五轮旧包复核

在 results/scenarios.csv 中 baseline 为纯订单流，winner 为开发期选出的分侧方案，dynamic 为广度开关，fixed 为固定分配，rotate 为多状态分配。whole 表示连续，late 表示 2025 年开始重置。

可以用原有第二轮和第四轮的压缩包复核核心策略。解压出 crypto2 和 crypto4 后，运行 `python3 engine/replay5.py /路径/crypto2 /路径/crypto4 /路径/replay5-lab`，使用尚不存在的目标目录。进入新目录运行 `python3 replay5.py`。脚本只建立本地精简仓库，不会推送。

**复核已通过。** 用第二轮和第四轮的交付压缩包独立还原数据，运行上述精简脚本。81 组的末值、年化收益和最大回撤与第五轮引擎全部一致。其中 63 组直接核对主表数据，另 18 组按单空 14% 的固定和动态分配在第五轮引擎单独补算。该脚本会检查六个 100 USDT 连续账户末值，偏差达到 0.02 USDT 即报错。它只复核核心策略，不含完整的 1,370 项筛选、专题实验或原始提交历史。
