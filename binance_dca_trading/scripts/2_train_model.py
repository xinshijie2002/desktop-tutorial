"""
脚本2: 训练模型
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pandas as pd
from datetime import datetime
from src.feature_engineering import FeatureEngineering
from src.label_generator import LabelGenerator
from src.model import TradingModel
from src.utils import setup_logger, load_config, ensure_dir, get_timestamp

def main():
    parser = argparse.ArgumentParser(description='训练量化交易模型')
    
    parser.add_argument('--data_file', type=str, required=True,
                       help='Data file path')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Config file path')
    parser.add_argument('--model_name', type=str, default=None,
                       help='Model name, optional')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Test set ratio')
    parser.add_argument('--val_size', type=float, default=0.1,
                       help='Validation set ratio')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logger('logs/training.log', level='INFO')
    
    logger.info("="*60)
    logger.info("开始训练模型")
    logger.info("="*60)
    
    # 加载配置
    config = load_config(args.config)
    logger.info(f"配置文件: {args.config}")
    
    # 加载数据
    logger.info(f"\n加载数据: {args.data_file}")
    df = pd.read_csv(args.data_file)
    df['datetime'] = pd.to_datetime(df['datetime'])
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")
    
    # 特征工程
    logger.info("\n[步骤1] 特征工程")
    fe = FeatureEngineering(config)
    df = fe.calculate_all_features(df)
    
    # 生成标签
    logger.info("\n[步骤2] 生成标签")
    label_config = config.get('label', {})
    label_gen = LabelGenerator(
        threshold_small=label_config.get('threshold_small', 0.005),
        threshold_target=label_config.get('threshold_target', 0.015),
        lookforward_periods=label_config.get('lookforward_periods', 10),
        use_max_return=label_config.get('use_max_return', True)
    )
    df = label_gen.generate_labels(df)
    label_gen.get_label_distribution(df)
    
    # 准备训练数据
    logger.info("\n[步骤3] 准备训练数据")
    model = TradingModel(config)
    feature_cols = fe.get_feature_columns(df)
    logger.info(f"特征数量: {len(feature_cols)}")
    
    train_ratio = 1.0 - args.test_size - args.val_size
    X_train, y_train, X_val, y_val, X_test, y_test, test_df = model.prepare_data(
        df, feature_cols, train_ratio, args.val_size, args.test_size
    )
    
    # 训练模型
    logger.info("\n[步骤4] 训练模型")
    model.train(X_train, y_train, X_val, y_val)
    
    # 特征重要性
    logger.info("\n[步骤5] Top 20 重要特征:")
    top_features = model.get_top_features(20)
    logger.info(f"\n{top_features.to_string()}")
    
    # 评估模型
    logger.info("\n[步骤6] 评估模型")
    eval_results = model.evaluate(X_test, y_test)
    
    # 保存模型
    logger.info("\n[步骤7] 保存模型")
    ensure_dir('data/models')
    
    if args.model_name:
        model_name = args.model_name
    else:
        symbol = config.get('data', {}).get('symbol', 'BTCUSDT')
        interval = config.get('data', {}).get('interval', '15m')
        timestamp = get_timestamp()
        model_name = f"{symbol}_{interval}_model_{timestamp}.pkl"
    
    model_path = os.path.join('data/models', model_name)
    
    # 保存模型元数据
    metadata = {
        'train_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'data_file': args.data_file,
        'data_shape': df.shape,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
        'accuracy': eval_results['accuracy'],
        'feature_count': len(feature_cols),
        'config': config
    }
    
    model.save(model_path, metadata)
    
    logger.info("\n" + "="*60)
    logger.info("训练完成！")
    logger.info("="*60)
    logger.info(f"模型路径: {model_path}")
    logger.info(f"测试集准确率: {eval_results['accuracy']:.4f}")


if __name__ == "__main__":
    main()
