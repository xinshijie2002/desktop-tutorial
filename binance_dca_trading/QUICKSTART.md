# 快速开始指南

## 1. 安装依赖

```bash
cd binance_dca_trading
pip install -r requirements.txt
```

## 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的币安API密钥
```

## 3. 下载数据

下载最近180天的BTCUSDT 15分钟数据：

```bash
python scripts/1_download_data.py --symbol BTCUSDT --interval 15m --days 180
```

或指定时间段：

```bash
python scripts/1_download_data.py --symbol BTCUSDT --interval 15m --start_date 2023-01-01 --end_date 2023-12-31
```

## 4. 训练模型

```bash
python scripts/2_train_model.py --data_file data/raw/BTCUSDT_15m_180days.csv
```

训练完成后，模型会保存在 `data/models/` 目录。

## 5. 回测

回测最近90天：

```bash
python scripts/3_backtest_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240101_120000.pkl \
    --data_file data/raw/BTCUSDT_15m_180days.csv \
    --days 90
```

或指定时间段：

```bash
python scripts/3_backtest_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240101_120000.pkl \
    --data_file data/raw/BTCUSDT_15m_180days.csv \
    --start_date 2023-07-01 \
    --end_date 2023-12-31
```

自定义DCA参数：

```bash
python scripts/3_backtest_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240101_120000.pkl \
    --data_file data/raw/BTCUSDT_15m_180days.csv \
    --initial_capital 10000 \
    --max_buy_times 5 \
    --take_profit_pct 0.03 \
    --save_trades \
    --save_plot
```

## 6. 实盘交易（谨慎！）

⚠️ **强烈建议先在测试网络测试！**

```bash
# 使用测试网络
python scripts/4_live_trading_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240101_120000.pkl \
    --testnet
```

主网交易（需要在config.yaml中启用）：

```bash
python scripts/4_live_trading_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240101_120000.pkl
```

## 完整流程示例

```bash
# 1. 下载数据
python scripts/1_download_data.py --symbol BTCUSDT --interval 15m --days 365

# 2. 训练模型
python scripts/2_train_model.py --data_file data/raw/BTCUSDT_15m_365days.csv

# 3. 回测（假设模型文件名为 BTCUSDT_15m_model_20240115_140530.pkl）
python scripts/3_backtest_dca.py \
    --model_file data/models/BTCUSDT_15m_model_20240115_140530.pkl \
    --data_file data/raw/BTCUSDT_15m_365days.csv \
    --days 90 \
    --save_trades \
    --save_plot

# 4. 查看回测结果
# 图表保存在: data/backtest_results/backtest_YYYYMMDD_HHMMSS.png
# 交易记录: data/backtest_results/trades_YYYYMMDD_HHMMSS.csv
```

## 调整DCA参数

编辑 `config.yaml` 文件中的 `dca_trading` 部分：

```yaml
dca_trading:
  initial_capital: 10000         # 初始资金
  max_buy_times: 5               # 最大买入次数
  first_buy_amount: 2000         # 首次买入金额
  add_position_amount: 2000      # 加仓金额
  prob_threshold: 0.6            # 买入概率阈值
  min_price_drop: 0.02           # 加仓最小价格下跌 2%
  take_profit_pct: 0.03          # 止盈 3%
```

## 常见问题

### 1. 如何获取币安API密钥？

登录币安 → 账户 → API管理 → 创建API → 只勾选"现货交易"权限

### 2. 测试网络如何使用？

访问 https://testnet.binance.vision/ 注册测试账户，获取测试API密钥

### 3. 模型准确率多少合适？

多分类问题，40-50%以上即可。关键看类别2（目标上涨）的precision和recall。

### 4. DCA策略适合什么情况？

- ✅ 适合：震荡市、慢牛市、长期看好的标的
- ❌ 不适合：快速暴跌、长期熊市

### 5. 如何优化策略？

- 调整止盈百分比（2-5%）
- 调整最大买入次数（3-8次）
- 调整概率阈值（0.5-0.8）
- 调整最小价格下跌幅度（1-5%）

## 目录结构

```
binance_dca_trading/
├── README.md                 # 项目文档
├── QUICKSTART.md            # 快速开始（本文件）
├── requirements.txt         # 依赖
├── config.yaml              # 配置文件
├── .env                     # API密钥（自己创建）
│
├── data/                    # 数据目录
│   ├── raw/                 # 原始数据
│   ├── processed/           # 处理后的数据
│   ├── models/              # 模型文件
│   └── backtest_results/    # 回测结果
│
├── logs/                    # 日志文件
│
├── src/                     # 源代码
│   ├── data_downloader.py
│   ├── feature_engineering.py
│   ├── label_generator.py
│   ├── model.py
│   ├── backtester_dca.py
│   └── trader_dca.py
│
└── scripts/                 # 可执行脚本
    ├── 1_download_data.py
    ├── 2_train_model.py
    ├── 3_backtest_dca.py
    └── 4_live_trading_dca.py
```

## 风险提示

⚠️ **重要**：
- 加密货币投资风险极高
- DCA策略在熊市中可能长期套牢
- 请只用你能承受损失的资金
- 建议先用小资金测试
- 定期监控系统运行状态

祝交易顺利！🚀
