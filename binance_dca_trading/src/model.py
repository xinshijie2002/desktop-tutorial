"""
交易模型模块
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import lightgbm as lgb
import joblib
from loguru import logger


class TradingModel:
    """交易预测模型"""
    
    def __init__(self, config: dict = None):
        """
        初始化模型
        
        参数:
            config: 配置字典
        """
        self.config = config or {}
        self.model = None
        self.feature_importance = None
        self.feature_columns = None
        
    def prepare_data(self, df: pd.DataFrame, feature_cols: list, 
                    train_ratio: float = 0.7, val_ratio: float = 0.1, 
                    test_ratio: float = 0.2) -> Tuple:
        """
        准备训练数据（按时间顺序分割）
        
        参数:
            df: 完整数据DataFrame
            feature_cols: 特征列名列表
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        
        返回:
            (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        # 移除缺失值
        df_clean = df.dropna()
        
        # 按时间顺序分割
        n = len(df_clean)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df_clean.iloc[:train_end]
        val_df = df_clean.iloc[train_end:val_end]
        test_df = df_clean.iloc[val_end:]
        
        logger.info(f"\n数据集划分:")
        logger.info(f"  训练集: {len(train_df):,} 条 ({len(train_df)/n*100:.1f}%)")
        logger.info(f"  验证集: {len(val_df):,} 条 ({len(val_df)/n*100:.1f}%)")
        logger.info(f"  测试集: {len(test_df):,} 条 ({len(test_df)/n*100:.1f}%)")
        
        # 分离特征和标签
        X_train = train_df[feature_cols]
        y_train = train_df['target']
        
        X_val = val_df[feature_cols]
        y_val = val_df['target']
        
        X_test = test_df[feature_cols]
        y_test = test_df['target']
        
        return X_train, y_train, X_val, y_val, X_test, y_test, test_df
    
    def train(self, X_train, y_train, X_val=None, y_val=None, params: dict = None):
        """
        训练模型
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            params: 模型参数
        """
        self.feature_columns = X_train.columns.tolist()
        
        # 计算类别权重
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        
        logger.info(f"\n类别权重: {class_weights}")
        
        # LightGBM参数
        default_params = self.config.get('model', {}).get('params', {})
        if not default_params:
            default_params = {
                'objective': 'multiclass',
                'num_class': 3,
                'metric': 'multi_logloss',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'max_depth': 7,
                'min_child_samples': 20,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1,
                'verbose': -1,
                'random_state': 42
            }
        
        if params:
            default_params.update(params)
        
        # 创建数据集
        train_data = lgb.Dataset(X_train, label=y_train, weight=y_train.map(class_weights))
        
        # 训练
        logger.info("\n开始训练模型...")
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            self.model = lgb.train(
                default_params,
                train_data,
                num_boost_round=self.config.get('model', {}).get('num_boost_round', 1000),
                valid_sets=[train_data, val_data],
                valid_names=['train', 'valid'],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=self.config.get('model', {}).get('early_stopping_rounds', 50)),
                    lgb.log_evaluation(period=100)
                ]
            )
        else:
            self.model = lgb.train(
                default_params,
                train_data,
                num_boost_round=500,
                callbacks=[lgb.log_evaluation(period=100)]
            )
        
        # 特征重要性
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importance()
        }).sort_values('importance', ascending=False)
        
        logger.info("\n训练完成!")
        
        return self
    
    def predict(self, X):
        """预测类别"""
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.model.predict(X).argmax(axis=1)
    
    def predict_proba(self, X):
        """预测概率"""
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test) -> Dict:
        """
        评估模型
        
        参数:
            X_test: 测试特征
            y_test: 测试标签
        
        返回:
            评估结果字典
        """
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        logger.info("\n" + "=" * 60)
        logger.info("模型评估结果")
        logger.info("=" * 60)
        
        # 准确率
        accuracy = accuracy_score(y_test, y_pred)
        logger.info(f"\n整体准确率: {accuracy:.4f}")
        
        # 分类报告
        logger.info("\n分类报告:")
        report = classification_report(
            y_test, y_pred,
            target_names=['下跌/横盘', '小幅上涨', '目标上涨'],
            digits=4
        )
        logger.info("\n" + report)
        
        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred)
        logger.info("\n混淆矩阵:")
        logger.info(f"\n{cm}")
        
        # 每个类别的预测概率统计
        logger.info("\n各类别预测概率统计:")
        for i in range(3):
            class_name = ['下跌/横盘', '小幅上涨', '目标上涨'][i]
            mean_proba = y_proba[:, i].mean()
            logger.info(f"  {class_name}: 平均概率 = {mean_proba:.4f}")
        
        logger.info("=" * 60 + "\n")
        
        return {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_proba
        }
    
    def get_top_features(self, n: int = 20) -> pd.DataFrame:
        """获取最重要的N个特征"""
        if self.feature_importance is not None:
            return self.feature_importance.head(n)
        return None
    
    def save(self, filepath: str, metadata: dict = None):
        """
        保存模型
        
        参数:
            filepath: 保存路径
            metadata: 元数据
        """
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'feature_columns': self.feature_columns,
            'feature_importance': self.feature_importance,
            'metadata': metadata or {}
        }, filepath)
        
        logger.info(f"\n模型已保存到: {filepath}")
    
    def load(self, filepath: str):
        """
        加载模型
        
        参数:
            filepath: 模型路径
        """
        data = joblib.load(filepath)
        self.model = data['model']
        self.feature_columns = data['feature_columns']
        self.feature_importance = data.get('feature_importance')
        
        logger.info(f"\n模型已加载: {filepath}")
        if 'metadata' in data:
            logger.info(f"模型元数据: {data['metadata']}")
        
        return self
