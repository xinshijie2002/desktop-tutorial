#!/bin/bash

# 币安现货DCA量化交易系统 - 一键启动脚本

echo "=========================================="
echo "币安现货DCA量化交易系统"
echo "=========================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查Python
if ! command -v python &> /dev/null; then
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}✗ Python未安装${NC}"
        exit 1
    else
        PYTHON_CMD=python3
    fi
else
    PYTHON_CMD=python
fi

echo -e "${GREEN}✓ Python已安装: $($PYTHON_CMD --version)${NC}"

# 检查虚拟环境
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo -e "${GREEN}✓ 虚拟环境已激活: $VIRTUAL_ENV${NC}"
else
    echo -e "${YELLOW}⚠ 虚拟环境未激活${NC}"
    echo "建议激活虚拟环境："
    echo "  source venv/bin/activate  # Linux/Mac"
    echo "  venv\\Scripts\\activate    # Windows"
    echo ""
fi

# 检查依赖
echo "检查依赖..."
$PYTHON_CMD -c "import pandas, numpy, lightgbm, binance, dotenv" 2>/dev/null
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ 依赖已安装${NC}"
else
    echo -e "${RED}✗ 依赖未完全安装${NC}"
    echo "运行: pip install -r requirements.txt"
    exit 1
fi

# 检查.env文件
if [ -f ".env" ]; then
    echo -e "${GREEN}✓ .env文件存在${NC}"
else
    echo -e "${YELLOW}⚠ .env文件不存在${NC}"
    echo "创建配置文件："
    echo "  cp .env.template .env"
    echo "  nano .env  # 填写API密钥"
    echo ""
fi

# 检查配置
echo ""
echo "测试配置..."
$PYTHON_CMD test_env_config.py
if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}配置检查完成！${NC}"
else
    echo -e "${RED}配置检查失败，请检查.env文件${NC}"
    exit 1
fi

echo ""
echo "=========================================="
echo "选择运行模式："
echo "=========================================="
echo ""
echo "1) 下载数据"
echo "2) 训练模型"
echo "3) 回测策略"
echo "4) 模拟交易 (WebSocket)"
echo "5) 模拟交易 (轮询)"
echo "6) 实盘交易 (谨慎!)"
echo "7) 退出"
echo ""
read -p "请选择 [1-7]: " choice

case $choice in
    1)
        echo ""
        echo "=========================================="
        echo "下载历史数据"
        echo "=========================================="
        read -p "交易对 [BTCUSDT]: " symbol
        symbol=${symbol:-BTCUSDT}
        read -p "K线周期 [5m]: " interval
        interval=${interval:-5m}
        read -p "开始日期 [2023-01-01]: " start_date
        start_date=${start_date:-2023-01-01}
        read -p "结束日期 [2026-07-01]: " end_date
        end_date=${end_date:-2026-07-01}
        
        echo ""
        echo "开始下载: $symbol $interval $start_date -> $end_date"
        $PYTHON_CMD scripts/1_download_data.py \
            --symbol $symbol \
            --interval $interval \
            --start_date $start_date \
            --end_date $end_date
        ;;
        
    2)
        echo ""
        echo "=========================================="
        echo "训练模型"
        echo "=========================================="
        read -p "数据文件路径: " data_file
        
        if [ -z "$data_file" ]; then
            echo -e "${RED}错误: 必须指定数据文件${NC}"
            exit 1
        fi
        
        echo ""
        echo "开始训练模型..."
        $PYTHON_CMD scripts/2_train_model.py --data_file $data_file
        ;;
        
    3)
        echo ""
        echo "=========================================="
        echo "回测DCA策略"
        echo "=========================================="
        read -p "模型文件路径: " model_file
        read -p "数据文件路径: " data_file
        
        if [ -z "$model_file" ] || [ -z "$data_file" ]; then
            echo -e "${RED}错误: 必须指定模型和数据文件${NC}"
            exit 1
        fi
        
        read -p "回测开始日期 [2023-01-01]: " start_date
        start_date=${start_date:-2023-01-01}
        read -p "回测结束日期 [2026-07-01]: " end_date
        end_date=${end_date:-2026-07-01}
        
        echo ""
        echo "开始回测..."
        $PYTHON_CMD scripts/3_backtest_dca.py \
            --model_file $model_file \
            --data_file $data_file \
            --start_date $start_date \
            --end_date $end_date \
            --save_trades \
            --save_plot
        ;;
        
    4)
        echo ""
        echo "=========================================="
        echo "Demo模拟交易 (WebSocket)"
        echo "=========================================="
        read -p "模型文件路径: " model_file
        
        if [ -z "$model_file" ]; then
            echo -e "${RED}错误: 必须指定模型文件${NC}"
            exit 1
        fi
        
        echo ""
        echo -e "${YELLOW}注意: 这是模拟交易，使用虚拟资金${NC}"
        echo ""
        read -p "确认开始? [y/N]: " confirm
        
        if [[ $confirm =~ ^[Yy]$ ]]; then
            echo ""
            echo "启动WebSocket模拟交易..."
            $PYTHON_CMD scripts/5_demo_trading_ws.py --model_file $model_file
        else
            echo "取消"
        fi
        ;;
        
    5)
        echo ""
        echo "=========================================="
        echo "Demo模拟交易 (轮询)"
        echo "=========================================="
        read -p "模型文件路径: " model_file
        
        if [ -z "$model_file" ]; then
            echo -e "${RED}错误: 必须指定模型文件${NC}"
            exit 1
        fi
        
        echo ""
        echo -e "${YELLOW}注意: 这是模拟交易，使用虚拟资金${NC}"
        echo ""
        read -p "确认开始? [y/N]: " confirm
        
        if [[ $confirm =~ ^[Yy]$ ]]; then
            echo ""
            echo "启动轮询模式模拟交易..."
            $PYTHON_CMD scripts/4_live_trading_dca.py --model_file $model_file --demo
        else
            echo "取消"
        fi
        ;;
        
    6)
        echo ""
        echo "=========================================="
        echo "⚠️  实盘交易 ⚠️"
        echo "=========================================="
        echo ""
        echo -e "${RED}警告: 实盘交易有风险，可能导致资金损失！${NC}"
        echo ""
        read -p "模型文件路径: " model_file
        
        if [ -z "$model_file" ]; then
            echo -e "${RED}错误: 必须指定模型文件${NC}"
            exit 1
        fi
        
        echo ""
        echo -e "${RED}你确定要开始实盘交易吗？${NC}"
        echo "建议先在Demo环境充分测试！"
        echo ""
        read -p "输入 'I UNDERSTAND THE RISKS' 确认: " confirm
        
        if [ "$confirm" = "I UNDERSTAND THE RISKS" ]; then
            echo ""
            echo "启动实盘交易..."
            $PYTHON_CMD scripts/4_live_trading_dca.py --model_file $model_file
        else
            echo "取消"
        fi
        ;;
        
    7)
        echo "退出"
        exit 0
        ;;
        
    *)
        echo -e "${RED}无效选择${NC}"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "完成"
echo "=========================================="
