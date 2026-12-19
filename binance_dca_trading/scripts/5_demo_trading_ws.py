"""
脚本5: WebSocket实时模拟交易
使用币安Demo Trading + WebSocket实现低延迟交易
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from src import DemoTrader, load_config, setup_logger, load_env, get_demo_api_key, get_demo_api_secret


def main():
    parser = argparse.ArgumentParser(description='Real-time demo trading with WebSocket')
    
    # 模型文件
    parser.add_argument('--model_file', type=str, required=True,
                       help='Path to trained model file (.pkl)')
    
    # API密钥
    parser.add_argument('--api_key', type=str, default=None,
                       help='Binance Demo Trading API Key (or set BINANCE_DEMO_API_KEY env)')
    parser.add_argument('--api_secret', type=str, default=None,
                       help='Binance Demo Trading API Secret (or set BINANCE_DEMO_API_SECRET env)')
    
    # 交易对和周期
    parser.add_argument('--symbol', type=str, default=None,
                       help='Trading pair, e.g. BTCUSDT (default from config)')
    parser.add_argument('--interval', type=str, default=None,
                       help='Kline interval, e.g. 5m, 15m (default from config)')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logger('logs/demo_trading.log', level='INFO')
    
    # 加载配置
    config = load_config()
    
    # 覆盖配置（如果命令行指定）
    if args.symbol:
        config.setdefault('live_trading', {})['symbol'] = args.symbol
    if args.interval:
        config.setdefault('live_trading', {})['interval'] = args.interval
    
    # 加载环境变量
    load_env()
    
    # 获取API密钥（优先级：命令行参数 > 环境变量）
    api_key = args.api_key or get_demo_api_key()
    api_secret = args.api_secret or get_demo_api_secret()
    
    if not api_key or not api_secret:
        logger.error("API credentials not provided!")
        logger.error("")
        logger.error("Please provide API credentials using one of these methods:")
        logger.error("")
        logger.error("Method 1: Create .env file (Recommended)")
        logger.error("  1. Copy .env.template to .env")
        logger.error("  2. Edit .env and fill in your API keys:")
        logger.error("     BINANCE_DEMO_API_KEY=your_key")
        logger.error("     BINANCE_DEMO_API_SECRET=your_secret")
        logger.error("")
        logger.error("Method 2: Set environment variables")
        logger.error("  Linux/Mac:")
        logger.error("    export BINANCE_DEMO_API_KEY='your_key'")
        logger.error("    export BINANCE_DEMO_API_SECRET='your_secret'")
        logger.error("  Windows PowerShell:")
        logger.error("    $env:BINANCE_DEMO_API_KEY='your_key'")
        logger.error("    $env:BINANCE_DEMO_API_SECRET='your_secret'")
        logger.error("")
        logger.error("Method 3: Use command line arguments")
        logger.error("  python scripts/5_demo_trading_ws.py --api_key YOUR_KEY --api_secret YOUR_SECRET")
        logger.error("")
        logger.error("Get Demo Trading API keys from:")
        logger.error("  https://www.binance.com/en/support/faq/how-to-test-my-functions-on-binance-spot-test-network-ab78f9a1b8824cf0a106b4229c76496d")
        logger.error("")
        if os.path.exists('.env'):
            logger.info("✓ .env file found - please check if API keys are filled in")
        else:
            logger.warning("✗ .env file not found - copy .env.template to .env")
        return
    
    logger.info("="*60)
    logger.info("Binance Demo Trading - WebSocket Mode")
    logger.info("="*60)
    logger.info(f"Model: {args.model_file}")
    logger.info(f"Symbol: {config.get('live_trading', {}).get('symbol', 'BTCUSDT')}")
    logger.info(f"Interval: {config.get('live_trading', {}).get('interval', '5m')}")
    logger.info(f"Mode: Demo Trading (Spot)")
    logger.info(f"Data: WebSocket (Real-time)")
    logger.info(f"REST API: https://demo-api.binance.com/api")
    logger.info(f"WebSocket Stream: wss://demo-stream.binance.com/ws")
    logger.info("="*60)
    
    try:
        # 创建交易器
        trader = DemoTrader(api_key, api_secret, config)
        
        # 初始化特征工程
        trader.initialize_features()
        
        # 加载模型
        trader.load_model(args.model_file)
        
        # 运行
        trader.run()
        
    except KeyboardInterrupt:
        logger.info("\nStopped by user")
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
