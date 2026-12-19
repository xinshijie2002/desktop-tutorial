"""
标签生成器 - 多分类
"""

import pandas as pd
import numpy as np
from typing import Dict
from loguru import logger


class LabelGenerator:
    """标签生成器 - 多分类"""
    
    def __init__(
        self,
        threshold_small: float = 0.005,
        threshold_target: float = 0.015,
        lookforward_periods: int = 10,
        use_max_return: bool = True
    ):
        """
        初始化标签生成器
        
        参数:
            threshold_small: 小幅上涨阈值 (默认0.5%)
            threshold_target: 目标上涨阈值 (默认1.5%)
            lookforward_periods: 前瞻周期数
            use_max_return: 是否使用最大收益（True）还是收盘价收益（False）
        """
        self.threshold_small = threshold_small
        self.threshold_target = threshold_target
        self.lookforward_periods = lookforward_periods
        self.use_max_return = use_max_return
        
        logger.info(f"标签生成器初始化:")
        logger.info(f"  小幅上涨阈值: {threshold_small*100:.2f}%")
        logger.info(f"  目标上涨阈值: {threshold_target*100:.2f}%")
        logger.info(f"  前瞻周期: {lookforward_periods}")
        logger.info(f"  使用最大收益: {use_max_return}")
    
    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        生成多分类标签
        
        类别定义:
        0: 下跌或横盘 (return < threshold_small)
        1: 小幅上涨 (threshold_small <= return < threshold_target)
        2: 目标上涨 (return >= threshold_target)
        
        参数:
            df: 包含价格数据的DataFrame
        
        返回:
            添加了target列的DataFrame
        """
        df = df.copy()
        
        logger.info("开始生成标签...")
        
        if self.use_max_return:
            # 使用未来N期的最高价计算最大收益
            future_high = df['high'].shift(-1).rolling(
                window=self.lookforward_periods
            ).max()
            df['future_max_return'] = (future_high / df['close']) - 1
            returns = df['future_max_return']
            logger.info("使用未来最高价计算收益")
        else:
            # 使用未来N期后的收盘价
            future_close = df['close'].shift(-self.lookforward_periods)
            df['future_return'] = (future_close / df['close']) - 1
            returns = df['future_return']
            logger.info("使用未来收盘价计算收益")
        
        # 生成标签
        df['target'] = 0  # 默认为下跌/横盘
        df.loc[returns >= self.threshold_small, 'target'] = 1  # 小幅上涨
        df.loc[returns >= self.threshold_target, 'target'] = 2  # 目标上涨
        
        # 获取标签分布
        distribution = self.get_label_distribution(df)
        
        return df
    
    def get_label_distribution(self, df: pd.DataFrame) -> Dict:
        """
        获取标签分布
        
        参数:
            df: 包含target列的DataFrame
        
        返回:
            标签分布字典
        """
        value_counts = df['target'].value_counts().sort_index()
        total = len(df[df['target'].notna()])
        
        if total == 0:
            logger.warning("没有有效标签")
            return {}
        
        distribution = {
            'class_0_count': int(value_counts.get(0, 0)),
            'class_1_count': int(value_counts.get(1, 0)),
            'class_2_count': int(value_counts.get(2, 0)),
            'class_0_pct': float(value_counts.get(0, 0) / total * 100),
            'class_1_pct': float(value_counts.get(1, 0) / total * 100),
            'class_2_pct': float(value_counts.get(2, 0) / total * 100),
            'total': total
        }
        
        logger.info("\n" + "="*50)
        logger.info("标签分布:")
        logger.info(f"  类别0 (下跌/横盘): {distribution['class_0_count']:,} ({distribution['class_0_pct']:.2f}%)")
        logger.info(f"  类别1 (小幅上涨):   {distribution['class_1_count']:,} ({distribution['class_1_pct']:.2f}%)")
        logger.info(f"  类别2 (目标上涨):   {distribution['class_2_count']:,} ({distribution['class_2_pct']:.2f}%)")
        logger.info(f"  总计: {distribution['total']:,}")
        logger.info("="*50 + "\n")
        
        return distribution
    
    def analyze_future_returns(self, df: pd.DataFrame) -> Dict:
        """
        分析未来收益分布
        
        参数:
            df: DataFrame
        
        返回:
            统计信息字典
        """
        if self.use_max_return and 'future_max_return' in df.columns:
            returns = df['future_max_return'].dropna()
        elif 'future_return' in df.columns:
            returns = df['future_return'].dropna()
        else:
            logger.warning("没有找到收益列")
            return {}
        
        stats = {
            'mean': returns.mean(),
            'median': returns.median(),
            'std': returns.std(),
            'min': returns.min(),
            'max': returns.max(),
            'positive_pct': (returns > 0).sum() / len(returns) * 100,
            'above_small_threshold_pct': (returns >= self.threshold_small).sum() / len(returns) * 100,
            'above_target_threshold_pct': (returns >= self.threshold_target).sum() / len(returns) * 100
        }
        
        logger.info("\n" + "="*50)
        logger.info("未来收益分析:")
        logger.info(f"  平均收益: {stats['mean']*100:.4f}%")
        logger.info(f"  中位数: {stats['median']*100:.4f}%")
        logger.info(f"  标准差: {stats['std']*100:.4f}%")
        logger.info(f"  最小值: {stats['min']*100:.2f}%")
        logger.info(f"  最大值: {stats['max']*100:.2f}%")
        logger.info(f"  正收益占比: {stats['positive_pct']:.2f}%")
        logger.info(f"  超过小幅上涨阈值: {stats['above_small_threshold_pct']:.2f}%")
        logger.info(f"  超过目标上涨阈值: {stats['above_target_threshold_pct']:.2f}%")
        logger.info("="*50 + "\n")
        
        return stats


def main():
    """测试函数"""
    # 生成模拟数据
    np.random.seed(42)
    n = 1000
    dates = pd.date_range(start='2023-01-01', periods=n, freq='15min')
    
    df = pd.DataFrame({
        'datetime': dates,
        'close': 100 + np.cumsum(np.random.randn(n) * 0.5),
        'high': 0,
        'low': 0
    })
    
    df['high'] = df['close'] + np.abs(np.random.randn(n)) * 0.5
    df['low'] = df['close'] - np.abs(np.random.randn(n)) * 0.5
    
    # 测试标签生成
    label_gen = LabelGenerator(
        threshold_small=0.005,
        threshold_target=0.015,
        lookforward_periods=10,
        use_max_return=True
    )
    
    df = label_gen.generate_labels(df)
    label_gen.analyze_future_returns(df)
    
    print(df[['datetime', 'close', 'target']].tail(20))


if __name__ == "__main__":
    from loguru import logger
    logger.add(lambda msg: print(msg, end=""))
    main()
