"""
脚本4: DCA实盘交易
⚠️ 警告：请谨慎使用，建议先在测试网络测试！
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from dotenv import load_dotenv
from src.feature_engineering import FeatureEngineering
from src.model import TradingModel
from src.trader_dca import DCATrader
from src.utils import setup_logger, load_config

def main():
    parser = argparse.ArgumentParser(description='DCA实盘交易')
    
    parser.add_argument('--model_file', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径')
    parser.add_argument('--env', type=str, default='.env',
                       help='环境变量文件路径')
    parser.add_argument('--testnet', action='store_true',
                       help='使用测试网络（推荐）')
    parser.add_argument('--update_interval', type=int, default=60,
                       help='更新间隔（秒）')
    
    args = parser.parse_args()
    
    # 加载环境变量
    load_dotenv(args.env)
    
    api_key = os.getenv('BINANCE_API_KEY')
    api_secret = os.getenv('BINANCE_API_SECRET')
    use_testnet = os.getenv('USE_TESTNET', 'true').lower() == 'true' or args.testnet
    
    if not api_key or not api_secret:
        print("错误：未找到API密钥！")
        print("请在 .env 文件中设置 BINANCE_API_KEY 和 BINANCE_API_SECRET")
        return
    
    # 设置日志
    logger = setup_logger('logs/trading_dca.log', level='INFO')
    
    logger.info("="*60)
    logger.info("DCA实盘交易系统")
    logger.info("="*60)
    
    if use_testnet:
        logger.info("⚠️  使用测试网络")
    else:
        logger.warning("⚠️⚠️⚠️  使用主网 - 真实资金交易！⚠️⚠️⚠️")
        confirm = input("\n确认使用主网进行真实交易？(输入 YES 继续): ")
        if confirm != "YES":
            logger.info("已取消")
            return
    
    # 加载配置
    config = load_config(args.config)
    logger.info(f"配置文件: {args.config}")
    
    # 检查是否启用实盘交易
    if not config.get('live_trading', {}).get('enabled', False):
        logger.error("实盘交易未启用！")
        logger.error("请在 config.yaml 中设置 live_trading.enabled: true")
        return
    
    # 加载模型
    logger.info(f"\n加载模型: {args.model_file}")
    model = TradingModel(config)
    model.load(args.model_file)
    
    # 初始化特征工程
    logger.info("\n初始化特征工程...")
    fe = FeatureEngineering(config)
    
    # 初始化交易器
    logger.info("\n初始化DCA交易器...")
    trader = DCATrader(
        api_key=api_key,
        api_secret=api_secret,
        config=config,
        use_testnet=use_testnet
    )
    
    # 显示账户信息
    logger.info("\n当前账户信息:")
    usdt_balance = trader.get_account_balance('USDT')
    logger.info(f"  USDT余额: ${usdt_balance:,.2f}")
    
    symbol = config.get('live_trading', {}).get('symbol', 'BTCUSDT')
    asset = symbol.replace('USDT', '')
    position = trader.get_position_quantity(asset)
    logger.info(f"  {asset}持仓: {position:.8f}")
    
    current_price = trader.get_current_price()
    logger.info(f"  当前价格: ${current_price:,.2f}")
    
    # 确认开始交易
    logger.info("\n准备开始实盘交易...")
    logger.info(f"交易对: {symbol}")
    logger.info(f"更新间隔: {args.update_interval} 秒")
    logger.info(f"最大买入次数: {config['dca_trading']['max_buy_times']}")
    logger.info(f"首次买入金额: ${config['dca_trading']['first_buy_amount']}")
    logger.info(f"止盈百分比: {config['dca_trading']['take_profit_pct']*100}%")
    
    confirm = input("\n确认开始交易？(输入 START 开始): ")
    if confirm != "START":
        logger.info("已取消")
        return
    
    # 运行交易循环
    try:
        trader.run_loop(
            model=model,
            feature_engineering=fe,
            update_interval=args.update_interval
        )
    except KeyboardInterrupt:
        logger.info("\n收到停止信号")
    except Exception as e:
        logger.error(f"\n发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
    finally:
        logger.info("\n交易已停止")
        logger.info("最终账户状态:")
        logger.info(f"  USDT余额: ${trader.get_account_balance('USDT'):,.2f}")
        logger.info(f"  {asset}持仓: {trader.get_position_quantity(asset):.8f}")


if __name__ == "__main__":
    main()
