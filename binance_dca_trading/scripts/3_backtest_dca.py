"""
脚本3: DCA策略回测
支持指定时间段回测
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pandas as pd
from datetime import datetime, timedelta
from src.feature_engineering import FeatureEngineering
from src.model import TradingModel
from src.backtester_dca import DCABacktester
from src.utils import setup_logger, load_config, ensure_dir, get_timestamp

def main():
    parser = argparse.ArgumentParser(description='DCA strategy backtest')
    
    parser.add_argument('--model_file', type=str, required=True,
                       help='Model file path')
    parser.add_argument('--data_file', type=str, required=True,
                       help='Data file path')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Config file path')
    
    # 回测时间段
    parser.add_argument('--start_date', type=str, default=None,
                       help='Backtest start date, format: YYYY-MM-DD')
    parser.add_argument('--end_date', type=str, default=None,
                       help='Backtest end date, format: YYYY-MM-DD')
    parser.add_argument('--days', type=int, default=None,
                       help='Or backtest recent N days')
    
    # DCA参数
    parser.add_argument('--initial_capital', type=float, default=None,
                       help='Initial capital')
    parser.add_argument('--max_buy_times', type=int, default=None,
                       help='Max buy times')
    parser.add_argument('--take_profit_pct', type=float, default=None,
                       help='Take profit percentage, e.g. 0.03 for 3%%')
    parser.add_argument('--prob_threshold', type=float, default=None,
                       help='Buy probability threshold')
    
    # 输出选项
    parser.add_argument('--save_trades', action='store_true',
                       help='Save trade records')
    parser.add_argument('--save_plot', action='store_true',
                       help='Save backtest chart')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logger('logs/backtest_dca.log', level='INFO')
    
    logger.info("="*60)
    logger.info("DCA策略回测")
    logger.info("="*60)
    
    # 加载配置
    config = load_config(args.config)
    logger.info(f"配置文件: {args.config}")
    
    # 覆盖配置（如果提供了命令行参数）
    if args.initial_capital:
        config['dca_trading']['initial_capital'] = args.initial_capital
    if args.max_buy_times:
        config['dca_trading']['max_buy_times'] = args.max_buy_times
    if args.take_profit_pct:
        config['dca_trading']['take_profit_pct'] = args.take_profit_pct
    if args.prob_threshold:
        config['dca_trading']['prob_threshold'] = args.prob_threshold
    
    # 加载数据
    logger.info(f"\n加载数据: {args.data_file}")
    df = pd.read_csv(args.data_file)
    df['datetime'] = pd.to_datetime(df['datetime'])
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"完整时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")
    
    # 特征工程
    logger.info("\n计算特征...")
    fe = FeatureEngineering(config)
    df = fe.calculate_all_features(df)
    feature_cols = fe.get_feature_columns(df)
    
    # 移除缺失值
    df_clean = df.dropna()
    logger.info(f"清洗后数据: {len(df_clean):,} 条")
    
    # 加载模型
    logger.info(f"\n加载模型: {args.model_file}")
    model = TradingModel(config)
    model.load(args.model_file)
    
    # 预测
    logger.info("\n执行预测...")
    X = df_clean[feature_cols]
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    logger.info(f"预测完成: {len(predictions):,} 条")
    
    # 确定回测时间段
    if args.days:
        end_date = df_clean['datetime'].max()
        start_date = end_date - timedelta(days=args.days)
        logger.info(f"\n回测最近 {args.days} 天")
    elif args.start_date:
        start_date = args.start_date
        end_date = args.end_date
        logger.info(f"\n回测时间段: {start_date} 至 {end_date or '数据结束'}")
    else:
        start_date = None
        end_date = None
        logger.info("\n回测全部数据")
    
    # 运行回测
    logger.info("\n开始DCA回测...")
    backtester = DCABacktester(config)
    results = backtester.run_backtest(
        df_clean,
        predictions,
        probabilities,
        start_date=start_date,
        end_date=end_date
    )
    
    if not results:
        logger.error("回测失败")
        return
    
    # 保存交易记录
    if args.save_trades or config.get('backtest', {}).get('save_trades', True):
        ensure_dir('data/backtest_results')
        trades_file = f"data/backtest_results/trades_{get_timestamp()}.csv"
        backtester.save_trades(trades_file)
    
    # 保存回测图表
    if args.save_plot or config.get('backtest', {}).get('save_plot', True):
        ensure_dir('data/backtest_results')
        plot_file = f"data/backtest_results/backtest_{get_timestamp()}.png"
        backtester.plot_results(results, save_path=plot_file)
    
    logger.info("\n" + "="*60)
    logger.info("回测完成！")
    logger.info("="*60)


if __name__ == "__main__":
    main()
