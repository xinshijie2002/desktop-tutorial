"""
特征工程模块
包含所有技术指标的计算
"""

import pandas as pd
import numpy as np
from typing import List
from loguru import logger


class FeatureEngineering:
    """技术指标特征工程"""
    
    def __init__(self, config: dict = None):
        """
        初始化特征工程
        
        参数:
            config: 配置字典
        """
        self.config = config or {}
        self.feature_names = []
        
    def calculate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有技术指标特征
        
        参数:
            df: DataFrame，必须包含 ['open', 'high', 'low', 'close', 'volume'] 列
        
        返回:
            包含所有特征的DataFrame
        """
        df = df.copy()
        
        logger.debug("开始计算技术指标特征...")
        
        # 每个阶段后 copy() 一次，合并内存块，避免 pandas 的
        # "DataFrame is highly fragmented" PerformanceWarning
        stages = [
            (self._price_features, "基础价格特征"),
            (self._kdj_features, "KDJ指标"),
            (self._ma_features, "移动平均线"),
            (self._macd_features, "MACD指标"),
            (self._stochrsi_features, "StochRSI指标"),
            (self._cross_features, "交叉组合特征"),
            (self._volume_features, "成交量特征"),
        ]
        for func, name in stages:
            df = func(df).copy()
            logger.debug(f"  ✓ {name}")
        
        feature_cols = self.get_feature_columns(df)
        logger.debug(f"特征计算完成！共 {len(feature_cols)} 个特征")
        
        return df
    
    def _price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """基础价格特征"""
        # 收益率
        df['returns'] = df['close'].pct_change()
        df['returns_3'] = df['close'].pct_change(3)
        df['returns_5'] = df['close'].pct_change(5)
        df['returns_10'] = df['close'].pct_change(10)
        
        # 波动率
        df['volatility_5'] = df['returns'].rolling(5).std()
        df['volatility_10'] = df['returns'].rolling(10).std()
        df['volatility_20'] = df['returns'].rolling(20).std()
        
        # 价格范围
        df['high_low_ratio'] = (df['high'] - df['low']) / df['close']
        df['close_open_ratio'] = (df['close'] - df['open']) / df['open']
        
        return df
    
    def _kdj_features(self, df: pd.DataFrame, n=9, m1=3, m2=3) -> pd.DataFrame:
        """KDJ指标特征"""
        # 计算KDJ
        low_min = df['low'].rolling(window=n).min()
        high_max = df['high'].rolling(window=n).max()
        
        rsv = (df['close'] - low_min) / (high_max - low_min + 1e-10) * 100
        df['kdj_k'] = rsv.ewm(com=m1-1, adjust=False).mean()
        df['kdj_d'] = df['kdj_k'].ewm(com=m2-1, adjust=False).mean()
        df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']
        
        # KDJ强度特征
        df['kdj_k_norm'] = (df['kdj_k'] - 50) / 50
        df['kdj_d_norm'] = (df['kdj_d'] - 50) / 50
        df['kdj_j_norm'] = (df['kdj_j'] - 50) / 50
        
        # 超买超卖
        df['kdj_k_overbought'] = (df['kdj_k'] > 80).astype(int)
        df['kdj_k_oversold'] = (df['kdj_k'] < 20).astype(int)
        df['kdj_overbought_strength'] = np.maximum(0, df['kdj_k'] - 80)
        df['kdj_oversold_strength'] = np.maximum(0, 20 - df['kdj_k'])
        
        # 线间距离
        df['kdj_k_d_diff'] = df['kdj_k'] - df['kdj_d']
        df['kdj_k_j_diff'] = df['kdj_k'] - df['kdj_j']
        df['kdj_d_j_diff'] = df['kdj_d'] - df['kdj_j']
        
        # 线间距离相对值
        df['kdj_k_d_ratio'] = df['kdj_k_d_diff'] / (np.abs(df['kdj_d']) + 1)
        
        # 距离变化量（动量）
        df['kdj_k_d_diff_change'] = df['kdj_k_d_diff'].diff()
        df['kdj_k_d_diff_change_3'] = df['kdj_k_d_diff'].diff(3)
        
        # KDJ变化率
        df['kdj_k_change'] = df['kdj_k'].diff()
        df['kdj_d_change'] = df['kdj_d'].diff()
        df['kdj_j_change'] = df['kdj_j'].diff()
        
        # 加速度
        df['kdj_k_acceleration'] = df['kdj_k_change'].diff()
        
        # 三线排列
        df['kdj_bullish_align'] = ((df['kdj_j'] > df['kdj_k']) & 
                                    (df['kdj_k'] > df['kdj_d'])).astype(int)
        df['kdj_bearish_align'] = ((df['kdj_j'] < df['kdj_k']) & 
                                    (df['kdj_k'] < df['kdj_d'])).astype(int)
        
        # 粘合状态
        kdj_std = pd.concat([df['kdj_k'], df['kdj_d'], df['kdj_j']], axis=1).std(axis=1)
        df['kdj_consolidation'] = (kdj_std < 5).astype(int)
        
        # 金叉死叉
        df['kdj_golden_cross'] = ((df['kdj_k'] > df['kdj_d']) & 
                                   (df['kdj_k'].shift(1) <= df['kdj_d'].shift(1))).astype(int)
        df['kdj_death_cross'] = ((df['kdj_k'] < df['kdj_d']) & 
                                  (df['kdj_k'].shift(1) >= df['kdj_d'].shift(1))).astype(int)
        
        # 统计特征
        df['kdj_k_ma3'] = df['kdj_k'].rolling(3).mean()
        df['kdj_k_ma5'] = df['kdj_k'].rolling(5).mean()
        df['kdj_k_std5'] = df['kdj_k'].rolling(5).std()
        
        return df
    
    def _ma_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """移动平均线特征"""
        # 计算MA
        df['ma14'] = df['close'].rolling(14).mean()
        df['ma30'] = df['close'].rolling(30).mean()
        df['ma90'] = df['close'].rolling(90).mean()
        
        # 价格与均线偏离度
        df['price_ma14_ratio'] = df['close'] / (df['ma14'] + 1e-10) - 1
        df['price_ma30_ratio'] = df['close'] / (df['ma30'] + 1e-10) - 1
        df['price_ma90_ratio'] = df['close'] / (df['ma90'] + 1e-10) - 1
        
        # 均线排列
        df['ma14_ma30_ratio'] = df['ma14'] / (df['ma30'] + 1e-10) - 1
        df['ma30_ma90_ratio'] = df['ma30'] / (df['ma90'] + 1e-10) - 1
        df['ma14_ma90_ratio'] = df['ma14'] / (df['ma90'] + 1e-10) - 1
        
        # 均线多空排列
        df['ma_bullish_align'] = ((df['ma14'] > df['ma30']) & 
                                   (df['ma30'] > df['ma90'])).astype(int)
        df['ma_bearish_align'] = ((df['ma14'] < df['ma30']) & 
                                   (df['ma30'] < df['ma90'])).astype(int)
        
        # 均线斜率
        df['ma14_slope'] = (df['ma14'] - df['ma14'].shift(5)) / (df['ma14'].shift(5) + 1e-10)
        df['ma30_slope'] = (df['ma30'] - df['ma30'].shift(10)) / (df['ma30'].shift(10) + 1e-10)
        df['ma90_slope'] = (df['ma90'] - df['ma90'].shift(20)) / (df['ma90'].shift(20) + 1e-10)
        
        # 均线距离
        ma_std = pd.concat([df['ma14'], df['ma30'], df['ma90']], axis=1).std(axis=1)
        df['ma_dispersion'] = ma_std / (df['close'] + 1e-10)
        df['ma14_ma30_distance'] = (df['ma14'] - df['ma30']) / (df['ma30'] + 1e-10)
        df['ma_distance_change'] = df['ma14_ma30_distance'].diff()
        
        # 均线金叉死叉
        df['ma14_30_golden_cross'] = ((df['ma14'] > df['ma30']) & 
                                       (df['ma14'].shift(1) <= df['ma30'].shift(1))).astype(int)
        df['ma14_30_death_cross'] = ((df['ma14'] < df['ma30']) & 
                                      (df['ma14'].shift(1) >= df['ma30'].shift(1))).astype(int)
        
        return df
    
    def _macd_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """MACD指标特征"""
        # 计算MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd_dif'] = exp1 - exp2
        df['macd_dea'] = df['macd_dif'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = (df['macd_dif'] - df['macd_dea']) * 2
        
        # MACD强度
        df['macd_dif_abs'] = np.abs(df['macd_dif'])
        df['macd_histogram_abs'] = np.abs(df['macd_histogram'])
        df['macd_strength'] = df['macd_histogram'] / (np.abs(df['macd_dea']) + 1e-10)
        
        # MACD方向
        df['macd_dif_positive'] = (df['macd_dif'] > 0).astype(int)
        df['macd_dea_positive'] = (df['macd_dea'] > 0).astype(int)
        df['macd_histogram_positive'] = (df['macd_histogram'] > 0).astype(int)
        
        # MACD变化
        df['macd_dif_change'] = df['macd_dif'].diff()
        df['macd_histogram_change'] = df['macd_histogram'].diff()
        df['macd_histogram_change_3'] = df['macd_histogram'].diff(3)
        
        # MACD金叉死叉
        df['macd_golden_cross'] = ((df['macd_dif'] > df['macd_dea']) & 
                                    (df['macd_dif'].shift(1) <= df['macd_dea'].shift(1))).astype(int)
        df['macd_death_cross'] = ((df['macd_dif'] < df['macd_dea']) & 
                                   (df['macd_dif'].shift(1) >= df['macd_dea'].shift(1))).astype(int)
        
        # 零轴穿越
        df['macd_dif_cross_zero_up'] = ((df['macd_dif'] > 0) & 
                                         (df['macd_dif'].shift(1) <= 0)).astype(int)
        df['macd_dif_cross_zero_down'] = ((df['macd_dif'] < 0) & 
                                           (df['macd_dif'].shift(1) >= 0)).astype(int)
        
        # 柱状图形态
        df['macd_histogram_expanding'] = (df['macd_histogram_change'] > 0).astype(int)
        df['macd_histogram_area_5'] = df['macd_histogram'].rolling(5).sum()
        
        # 背离特征
        price_high_5 = df['close'].rolling(5).max()
        macd_high_5 = df['macd_dif'].rolling(5).max()
        df['macd_bearish_divergence'] = ((df['close'] >= price_high_5) & 
                                          (df['macd_dif'] < macd_high_5)).astype(int)
        
        price_low_5 = df['close'].rolling(5).min()
        macd_low_5 = df['macd_dif'].rolling(5).min()
        df['macd_bullish_divergence'] = ((df['close'] <= price_low_5) & 
                                          (df['macd_dif'] > macd_low_5)).astype(int)
        
        return df
    
    def _stochrsi_features(self, df: pd.DataFrame, period=14, smoothK=3, smoothD=3) -> pd.DataFrame:
        """StochRSI指标特征"""
        # 计算RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        # 计算StochRSI
        rsi_min = rsi.rolling(window=period).min()
        rsi_max = rsi.rolling(window=period).max()
        stochrsi = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)
        
        df['stochrsi_k'] = stochrsi.rolling(window=smoothK).mean()
        df['stochrsi_d'] = df['stochrsi_k'].rolling(window=smoothD).mean()
        
        # StochRSI强度
        df['stochrsi_k_overbought'] = (df['stochrsi_k'] > 0.8).astype(int)
        df['stochrsi_k_oversold'] = (df['stochrsi_k'] < 0.2).astype(int)
        
        # StochRSI变化
        df['stochrsi_k_change'] = df['stochrsi_k'].diff()
        df['stochrsi_k_d_diff'] = df['stochrsi_k'] - df['stochrsi_d']
        
        # StochRSI金叉死叉
        df['stochrsi_golden_cross'] = ((df['stochrsi_k'] > df['stochrsi_d']) & 
                                        (df['stochrsi_k'].shift(1) <= df['stochrsi_d'].shift(1))).astype(int)
        df['stochrsi_death_cross'] = ((df['stochrsi_k'] < df['stochrsi_d']) & 
                                       (df['stochrsi_k'].shift(1) >= df['stochrsi_d'].shift(1))).astype(int)
        
        # MA_StochRSI
        df['ma_stochrsi'] = df['stochrsi_k'].rolling(5).mean()
        df['stochrsi_ma_diff'] = df['stochrsi_k'] - df['ma_stochrsi']
        df['ma_stochrsi_slope'] = df['ma_stochrsi'].diff(3)
        
        return df
    
    def _cross_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """多指标交叉组合特征"""
        # KDJ + MACD 共振
        df['kdj_macd_double_golden'] = (df['kdj_golden_cross'] & 
                                         df['macd_golden_cross']).astype(int)
        df['kdj_macd_double_death'] = (df['kdj_death_cross'] & 
                                        df['macd_death_cross']).astype(int)
        
        # 超买超卖共振
        df['oversold_resonance'] = (df['kdj_k_oversold'] & 
                                     df['stochrsi_k_oversold']).astype(int)
        df['overbought_resonance'] = (df['kdj_k_overbought'] & 
                                       df['stochrsi_k_overbought']).astype(int)
        
        # 趋势+动量共振
        df['strong_bullish'] = ((df['ma_bullish_align'] == 1) & 
                                 (df['macd_dif'] > df['macd_dea']) & 
                                 (df['macd_dif'] > 0) &
                                 (df['kdj_k'] > df['kdj_d'])).astype(int)
        
        df['strong_bearish'] = ((df['ma_bearish_align'] == 1) & 
                                 (df['macd_dif'] < df['macd_dea']) & 
                                 (df['macd_dif'] < 0) &
                                 (df['kdj_k'] < df['kdj_d'])).astype(int)
        
        # MA金叉 + MACD金叉
        df['ma_macd_double_golden'] = (df['ma14_30_golden_cross'] & 
                                        df['macd_golden_cross']).astype(int)
        
        # 指标一致性评分
        bullish_signals = (
            (df['kdj_k'] > df['kdj_d']).astype(int) +
            (df['macd_dif'] > df['macd_dea']).astype(int) +
            (df['ma14'] > df['ma30']).astype(int) +
            (df['stochrsi_k'] > df['stochrsi_d']).astype(int)
        )
        df['bullish_consensus'] = bullish_signals / 4
        
        # 背离+极端值组合
        df['top_reversal_signal'] = (df['kdj_k_overbought'] & 
                                      df['macd_bearish_divergence']).astype(int)
        df['bottom_reversal_signal'] = (df['kdj_k_oversold'] & 
                                         df['macd_bullish_divergence']).astype(int)
        
        return df
    
    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """成交量特征"""
        # 成交量变化
        df['volume_change'] = df['volume'].pct_change()
        df['volume_ma5'] = df['volume'].rolling(5).mean()
        df['volume_ma10'] = df['volume'].rolling(10).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_ma5'] + 1e-10)
        
        # 量价关系
        df['price_volume_corr'] = df['close'].rolling(10).corr(df['volume'])
        
        # 成交量突增
        df['volume_surge'] = (df['volume'] > df['volume_ma10'] * 2).astype(int)
        
        return df
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """获取所有特征列名"""
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'timestamp', 'datetime',
                       'future_return', 'target', 'future_max_return']
        feature_cols = [col for col in df.columns if col not in exclude_cols and not col.startswith('Unnamed')]
        return feature_cols
