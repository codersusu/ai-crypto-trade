# AI Trade Lab

以可复算的加密资产历史模拟，研究小账户的收益、风险和交易可行性。仅研究，不连接账户。收益以 USDT 计，不代表未来表现。

- [研究记录](RESEARCH.md) 汇总各轮结论、失败原因与待验证的问题。
- [实验方法](METHODS.md) 记录选币、成本、风控和复算方法。
- engine 存放核心计算程序，research 放独立的专题实验。行情快照和大体积流水不进版本库。

第五轮以 100 USDT 为主账户，同时测试 1,000 与 10,000 USDT。多空选币由策略负责，基金经理只根据市场信号决定各策略的预算和现金留存。

## 复算

离线研究包附带冻结的行情快照和复算输入。Git 版本保留三个核心文档、程序、实验配置、衍生结果和来源索引。行情明细和完整订单流水留在本地。运行环境为 Linux，Python 3.12，支持 C++17 的 g++，依赖见 requirements.txt。回测没有账户接口，所有资金均为模拟。

从离线包根目录执行 `bash reproduce.sh`。输出会写回 results，建议在副本重算。研究只更新 README.md、RESEARCH.md、METHODS.md，专题文件夹只放代码和数据。在 results/scenarios.csv 中 baseline 为纯订单流，winner 为开发期选出的分侧方案，dynamic 为广度开关，fixed 为固定分配，rotate 为多状态分配。whole 表示连续，late 表示 2025 年开始重置。cagr 和 dd 为小数。

完整复算需要离线包内的 inputs、research/micro 下六个文件及 research/options 下的行情输入。公开 Git 库不分发原始行情。下载完整 ZIP 并解压后进入 ai-trade-lab，安装依赖并启动重放。

```bash
python3 -m pip install -r requirements.txt
bash reproduce.sh
```

如只需校验已经生成的结果，直接执行 `python3 engine/verify.py`。还可以用原有第二轮和第四轮的压缩包复核核心策略。解压出 crypto2 和 crypto4 后，运行 `python3 engine/replay5.py /路径/crypto2 /路径/crypto4 /路径/replay5-lab`，使用尚不存在的目标目录。进入新目录运行 `python3 replay5.py`。脚本只建立本地精简仓库，不会推送。

**复核已通过。** 用第二轮和第四轮的交付压缩包独立还原数据，运行下方脚本。81 组的末值、年化收益和最大回撤与第五轮引擎全部一致。其中 63 组直接核对主表数据，另 18 组按单空 14% 的固定和动态分配在第五轮引擎单独补算。该脚本会检查六个 100 USDT 连续账户末值，偏差达到 0.02 USDT 即报错。它只复核核心策略，不含完整的 1,370 项筛选、专题实验或原始提交历史。
