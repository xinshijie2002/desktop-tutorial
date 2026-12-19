# 币安现货DCA量化交易系统

基于机器学习的币安现货多分类预测 + DCA（定投）策略交易系统

## 核心策略：DCA (Dollar Cost Averaging)

### 策略特点

- ✅ **无止损**：采用DCA策略，不设置止损
- ✅ **智能加仓**：浮亏时，只在价格更低时加仓
- ✅ **浮盈锁定**：浮盈状态不再买入，等待卖出
- ✅ **机器学习信号**：使用多分类模型判断买入时机
- ✅ **成本摊薄**：通过多次买入降低平均成本

### 交易逻辑

```
状态1：空仓
  └─> 模型预测类别2（目标上涨>=1.5%）且概率>阈值 → 首次买入

状态2：持仓且浮亏（当前价格 < 平均成本）
  └─> 模型预测类别2 且 当前价格 < 上次买入价 → 加仓买入

状态3：持仓且浮盈（当前价格 >= 平均成本）
  └─> 不再买入，等待卖出信号
  └─> 盈利达到目标（如3%）→ 全部卖出

状态4：持有达到最大次数
  └─> 不再买入，等待价格上涨后卖出
```

## 功能特点

- ✅ 自动下载币安历史K线数据（**可指定起止时间**）
- ✅ 120+技术指标特征工程（KDJ、MA、MACD、StochRSI等）
- ✅ 多分类预测模型（LightGBM）
  - 类别0：下跌/横盘
  - 类别1：小幅上涨（0.5%-1.5%）
  - 类别2：目标上涨（>=1.5%）
- ✅ DCA回测系统（**支持时间段回测**）
- ✅ 完整的加仓逻辑（成本、次数、价格控制）
- ✅ 实盘DCA交易（支持币安现货API）

## 系统要求

- Python 3.8+
- 币安账户（需要API Key）

## 安装步骤

### 1. 进入项目目录

```bash
cd binance_dca_trading
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env` 并填入你的币安API密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_api_secret_here
```

### 5. 配置参数

编辑 `config.yaml` 根据需求调整DCA参数

## 使用流程

### 步骤1：下载数据（支持指定时间段）

```bash
python scripts/1_download_data.py
```

参数说明：
- `--symbol`: 交易对，默认 BTCUSDT
- `--interval`: K线周期，默认 15m
- `--start_date`: 开始日期，格式 YYYY-MM-DD
- `--end_date`: 结束日期，格式 YYYY-MM-DD（默认当前日期）

示例：

```bash
# 下载2023年全年数据
python scripts/1_download_data.py --symbol BTCUSDT --interval 15m --start_date 2023-01-01 --end_date 2023-12-31

# 下载最近180天数据
python scripts/1_download_data.py --symbol ETHUSDT --interval 15m --days 180

# 下载从某日期到现在的数据
python scripts/1_download_data.py --symbol BTCUSDT --start_date 2023-06-01
```

### 步骤2：训练模型

```bash
python scripts/2_train_model.py
```

参数说明：
- `--data_file`: 数据文件路径
- `--model_name`: 保存的模型名称
- `--test_size`: 测试集比例
- `--val_size`: 验证集比例

### 步骤3：DCA回测（支持指定时间段）

```bash
python scripts/3_backtest_dca.py
```

参数说明：
- `--model_file`: 模型文件路径
- `--data_file`: 测试数据路径
- `--initial_capital`: 初始资金
- `--prob_threshold`: 买入概率阈值
- `--start_date`: 回测开始日期（可选）
- `--end_date`: 回测结束日期（可选）
- `--max_buy_times`: 最大买入次数（默认5次）
- `--take_profit_pct`: 止盈百分比（默认3%）

示例：

```bash
# 回测2023年下半年
python scripts/3_backtest_dca.py --start_date 2023-07-01 --end_date 2023-12-31

# 回测最近3个月
python scripts/3_backtest_dca.py --days 90

# 自定义DCA参数
python scripts/3_backtest_dca.py --max_buy_times 8 --take_profit_pct 5
```

### 步骤4：实盘DCA交易（谨慎使用）

```bash
python scripts/4_live_trading_dca.py
```

⚠️ **警告**：实盘交易有风险，建议先用小资金测试！

## DCA策略配置

### config.yaml 主要参数

```yaml
# 数据配置
data:
  symbol: BTCUSDT
  interval: 15m
  start_date: "2023-01-01"  # 可选，不填则使用days
  end_date: null             # 可选，默认当前日期
  lookback_days: 365         # 如果不指定start_date，则使用天数

# 标签配置
label:
  threshold_small: 0.005    # 小幅上涨阈值 0.5%
  threshold_target: 0.015   # 目标上涨阈值 1.5%
  lookforward_periods: 10   # 前瞻周期数

# 模型配置
model:
  type: lightgbm
  learning_rate: 0.05
  num_leaves: 31
  max_depth: 7

# DCA交易配置
dca_trading:
  initial_capital: 10000         # 初始资金
  fee_rate: 0.001                # 手续费 0.1%
  
  # 买入策略
  max_buy_times: 5               # 最大买入次数（含首次）
  first_buy_amount: 2000         # 首次买入金额
  add_position_amount: 2000      # 每次加仓金额
  prob_threshold: 0.6            # 买入概率阈值（模型预测类别2的概率）
  
  # 加仓条件
  min_price_drop: 0.02           # 加仓最小价格下跌（相对上次买入价）2%
  allow_profit_buy: false        # 浮盈时是否允许买入（DCA策略设为false）
  
  # 卖出策略
  take_profit_pct: 0.03          # 止盈百分比 3%（相对平均成本）
  sell_all_positions: true       # 止盈时是否全部卖出
  
  # 风险控制
  max_position_ratio: 0.95       # 最大仓位比例（资金利用率）
  reserve_ratio: 0.05            # 保留资金比例

# 回测配置
backtest:
  start_date: null               # 回测开始日期（可选）
  end_date: null                 # 回测结束日期（可选）
  days: null                     # 或者使用最近N天
```

## DCA策略说明

### 买入逻辑

```python
# 首次买入条件
if 持仓 == 0 and 模型预测 == 2 and 预测概率 > 阈值:
    买入(首次买入金额)

# 加仓条件（同时满足）
if 持仓 > 0 and 浮亏状态 and 模型预测 == 2 and 预测概率 > 阈值:
    if 当前价格 < 上次买入价 * (1 - 最小下跌幅度):
        if 买入次数 < 最大买入次数:
            买入(加仓金额)
```

### 卖出逻辑

```python
# 止盈卖出
if 持仓 > 0:
    当前盈亏比例 = (当前价格 - 平均成本) / 平均成本
    if 当前盈亏比例 >= 止盈百分比:
        卖出全部持仓
```

### 示例场景

```
初始资金: $10,000
首次买入: $2,000
加仓金额: $2,000
最大次数: 5次
止盈: 3%

场景1: 顺利止盈
时间    价格    操作          持仓成本   持仓量   盈亏
T1     $100    买入$2000     $100      20      $0
T2     $102    -             $100      20      +$40
T3     $103    卖出全部      -         0       +$60 (止盈3%)

场景2: DCA加仓
时间    价格    操作          持仓成本   持仓量   盈亏
T1     $100    买入$2000     $100      20      $0
T2     $95     加仓$2000     $97.5     40.95   -$102
T3     $92     加仓$2000     $95.5     62.68   -$219
T4     $98     -             $95.5     62.68   +$157
T5     $98.36  卖出全部      -         0       +$179 (止盈3%)
```

## 项目结构

```
binance_dca_trading/
├── src/                    # 核心代码
│   ├── data_downloader.py  # 数据下载（支持时间段）
│   ├── feature_engineering.py  # 特征工程
│   ├── model.py            # 模型
│   ├── backtester_dca.py   # DCA回测
│   └── trader_dca.py       # DCA实盘交易
├── scripts/                # 执行脚本
├── data/                   # 数据存储
├── logs/                   # 日志
└── config.yaml             # 配置文件
```

## 监控和日志

日志文件保存在 `logs/` 目录：
- `data_download.log`: 数据下载日志
- `training.log`: 模型训练日志
- `backtest_dca.log`: DCA回测日志
- `trading_dca.log`: DCA实盘交易日志

每次交易都会记录：
- 买入/卖出时间
- 价格
- 数量
- 持仓成本
- 买入次数
- 盈亏状态

## 风险提示

### DCA策略风险

1. **持续下跌风险**：如果价格持续下跌，会不断加仓，资金可能耗尽
2. **长期套牢**：熊市中可能长期无法止盈
3. **机会成本**：资金被套牢，错过其他机会
4. **模型失效**：市场环境变化导致模型预测失准

### 建议

1. **控制买入次数**：不要设置太多次（建议3-5次）
2. **合理分配资金**：不要一次性投入全部资金
3. **选择优质标的**：DCA适合长期看好的币种（BTC、ETH）
4. **定期重训模型**：每月或每季度用新数据重新训练
5. **监控资金占用**：避免资金全部套牢
6. **设置最大亏损**：虽然不止损，但可设置最大亏损预警

## 常见问题

### 1. DCA策略适合什么市场？

- ✅ 适合：震荡市、慢牛市
- ❌ 不适合：快速暴跌、长期熊市

### 2. 如何设置合理的买入次数？

- 小资金（<$5000）：3次
- 中等资金（$5000-$20000）：5次
- 大资金（>$20000）：5-8次

### 3. 止盈百分比如何设置？

- 保守：2-3%
- 平衡：3-5%
- 激进：5-10%

根据币种波动性调整，BTC可用2-3%，山寨币可用5-10%

### 4. 为什么浮盈不买入？

浮盈说明判断正确，此时买入会提高成本，降低盈利空间。DCA是用来摊薄成本的，不是追涨的。

### 5. 如何避免资金全部套牢？

- 设置合理的 `max_position_ratio`（如80%）
- 保留 `reserve_ratio`（如20%）作为应急资金
- 同时运行多个策略分散风险

## 性能优化建议

1. **特征优化**：根据回测结果调整特征权重
2. **模型集成**：使用多个模型投票决策
3. **动态参数**：根据市场波动率调整买入金额和次数
4. **市场环境识别**：区分牛熊市，调整策略参数

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License

## 免责声明

本项目仅供学习和研究使用，作者不对使用本系统造成的任何损失负责。
DCA策略在特定市场条件下可能导致巨大亏损。
投资有风险，入市需谨慎！

---

**开发者**: 量化交易团队  
**策略**: DCA (Dollar Cost Averaging)  
**最后更新**: 2024-01
