"""
工具函数模块
"""

import yaml
import os
from pathlib import Path
from loguru import logger
from datetime import datetime
from typing import Dict, Any
from dotenv import load_dotenv


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    加载配置文件，支持从.env文件读取环境变量
    
    参数:
        config_path: 配置文件路径
    
    返回:
        配置字典
    """
    # 加载.env文件（如果存在）
    load_dotenv()
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 从环境变量覆盖配置（优先级：环境变量 > .env文件 > config.yaml）
    # 交易对
    if os.getenv('TRADING_SYMBOL'):
        config.setdefault('live_trading', {})['symbol'] = os.getenv('TRADING_SYMBOL')
    
    # K线周期
    if os.getenv('TRADING_INTERVAL'):
        config.setdefault('live_trading', {})['interval'] = os.getenv('TRADING_INTERVAL')
        config.setdefault('data', {})['interval'] = os.getenv('TRADING_INTERVAL')
    
    # DCA交易参数
    if os.getenv('FIRST_BUY_AMOUNT'):
        config.setdefault('dca_trading', {})['first_buy_amount'] = float(os.getenv('FIRST_BUY_AMOUNT'))
    
    if os.getenv('ADD_POSITION_AMOUNT'):
        config.setdefault('dca_trading', {})['add_position_amount'] = float(os.getenv('ADD_POSITION_AMOUNT'))
    
    if os.getenv('MAX_BUY_TIMES'):
        config.setdefault('dca_trading', {})['max_buy_times'] = int(os.getenv('MAX_BUY_TIMES'))
    
    if os.getenv('TAKE_PROFIT_PCT'):
        config.setdefault('dca_trading', {})['take_profit_pct'] = float(os.getenv('TAKE_PROFIT_PCT'))
    
    if os.getenv('PROB_THRESHOLD'):
        config.setdefault('dca_trading', {})['prob_threshold'] = float(os.getenv('PROB_THRESHOLD'))
    
    if os.getenv('MIN_PRICE_DROP'):
        config.setdefault('dca_trading', {})['min_price_drop'] = float(os.getenv('MIN_PRICE_DROP'))
    
    return config


def setup_logger(log_file: str, level: str = "INFO"):
    """
    设置日志记录器，支持从环境变量读取日志级别
    
    参数:
        log_file: 日志文件路径
        level: 日志级别（可以被环境变量LOG_LEVEL覆盖）
    """
    # 从环境变量读取日志级别
    env_level = os.getenv('LOG_LEVEL')
    if env_level:
        level = env_level.upper()
    
    # 确保日志目录存在
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    # 移除默认处理器
    logger.remove()
    
    # 添加控制台处理器
    logger.add(
        sink=lambda msg: print(msg, end=""),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=level,
        colorize=True
    )
    
    # 添加文件处理器
    logger.add(
        sink=log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level=level,
        rotation="10 MB",
        retention="30 days",
        encoding="utf-8"
    )
    
    return logger


def ensure_dir(directory: str):
    """
    确保目录存在，不存在则创建
    
    参数:
        directory: 目录路径
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def format_number(num: float, decimals: int = 2) -> str:
    """
    格式化数字显示
    
    参数:
        num: 数字
        decimals: 小数位数
    
    返回:
        格式化后的字符串
    """
    return f"{num:,.{decimals}f}"


def calculate_profit_pct(entry_price: float, exit_price: float) -> float:
    """
    计算收益百分比
    
    参数:
        entry_price: 买入价格
        exit_price: 卖出价格
    
    返回:
        收益百分比
    """
    return (exit_price - entry_price) / entry_price * 100


def get_timestamp() -> str:
    """
    获取当前时间戳字符串
    
    返回:
        格式化的时间戳
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_interval_to_minutes(interval: str) -> int:
    """
    将K线周期转换为分钟数
    
    参数:
        interval: K线周期，如 '1m', '5m', '15m', '1h', '4h', '1d'
    
    返回:
        分钟数
    """
    interval_map = {
        '1m': 1,
        '3m': 3,
        '5m': 5,
        '15m': 15,
        '30m': 30,
        '1h': 60,
        '2h': 120,
        '4h': 240,
        '6h': 360,
        '8h': 480,
        '12h': 720,
        '1d': 1440,
        '3d': 4320,
        '1w': 10080,
        '1M': 43200
    }
    
    return interval_map.get(interval, 15)


def validate_config(config: Dict[str, Any]) -> bool:
    """
    验证配置文件的完整性
    
    参数:
        config: 配置字典
    
    返回:
        是否有效
    """
    required_keys = ['data', 'label', 'model', 'dca_trading']
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"配置文件缺少必需的键: {key}")
    
    return True


def save_model_metadata(model_path: str, metadata: Dict[str, Any]):
    """
    保存模型元数据
    
    参数:
        model_path: 模型路径
        metadata: 元数据字典
    """
    metadata_path = model_path.replace('.pkl', '_metadata.yaml')
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        yaml.dump(metadata, f, allow_unicode=True)


def load_model_metadata(model_path: str) -> Dict[str, Any]:
    """
    加载模型元数据
    
    参数:
        model_path: 模型路径
    
    返回:
        元数据字典
    """
    metadata_path = model_path.replace('.pkl', '_metadata.yaml')
    
    if not os.path.exists(metadata_path):
        return {}
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = yaml.safe_load(f)
    
    return metadata


class PerformanceMetrics:
    """性能指标计算类"""
    
    @staticmethod
    def calculate_sharpe_ratio(returns, risk_free_rate=0, periods_per_year=252):
        """
        计算夏普比率
        
        参数:
            returns: 收益率序列
            risk_free_rate: 无风险利率
            periods_per_year: 每年周期数
        
        返回:
            夏普比率
        """
        import numpy as np
        
        excess_returns = returns - risk_free_rate
        if excess_returns.std() == 0:
            return 0
        
        return np.sqrt(periods_per_year) * excess_returns.mean() / excess_returns.std()
    
    @staticmethod
    def calculate_max_drawdown(cumulative_returns):
        """
        计算最大回撤
        
        参数:
            cumulative_returns: 累计收益率序列
        
        返回:
            最大回撤百分比
        """
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min() * 100
    
    @staticmethod
    def calculate_win_rate(trades):
        """
        计算胜率
        
        参数:
            trades: 交易列表，每个元素包含profit字段
        
        返回:
            胜率百分比
        """
        if len(trades) == 0:
            return 0
        
        winning_trades = sum(1 for t in trades if t.get('profit', 0) > 0)
        return winning_trades / len(trades) * 100
    
    @staticmethod
    def calculate_profit_factor(trades):
        """
        计算盈亏比
        
        参数:
            trades: 交易列表
        
        返回:
            盈亏比
        """
        total_profit = sum(t.get('profit', 0) for t in trades if t.get('profit', 0) > 0)
        total_loss = abs(sum(t.get('profit', 0) for t in trades if t.get('profit', 0) < 0))
        
        if total_loss == 0:
            return float('inf') if total_profit > 0 else 0
        
        return total_profit / total_loss
