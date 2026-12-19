"""
环境变量加载工具

支持从.env文件和环境变量加载配置
"""

import os
from typing import Tuple, Optional, Dict
from pathlib import Path
from dotenv import load_dotenv


def load_env() -> bool:
    """
    加载.env文件
    
    Returns:
        bool: 是否成功加载
    """
    # 查找.env文件（项目根目录）
    project_root = Path(__file__).parent.parent
    env_file = project_root / '.env'
    
    if env_file.exists():
        load_dotenv(env_file)
        return True
    return False


def load_env_file() -> bool:
    """
    加载.env文件（别名，保持向后兼容）
    
    Returns:
        bool: 是否成功加载
    """
    return load_env()


def check_env_file() -> bool:
    """
    检查.env文件是否存在
    
    Returns:
        bool: 文件是否存在
    """
    project_root = Path(__file__).parent.parent
    env_file = project_root / '.env'
    return env_file.exists()


def get_demo_api_key() -> Optional[str]:
    """
    获取Demo API Key
    
    Returns:
        str: API Key 或 None
    """
    load_env()
    return os.getenv('BINANCE_DEMO_API_KEY')


def get_demo_api_secret() -> Optional[str]:
    """
    获取Demo API Secret
    
    Returns:
        str: API Secret 或 None
    """
    load_env()
    return os.getenv('BINANCE_DEMO_API_SECRET')


def validate_demo_credentials() -> bool:
    """
    验证Demo API密钥是否已配置
    
    Returns:
        bool: 密钥是否已配置
    """
    api_key = get_demo_api_key()
    api_secret = get_demo_api_secret()
    return bool(api_key and api_secret and 
                api_key != 'your_demo_api_key_here' and
                api_secret != 'your_demo_api_secret_here')


def load_api_credentials(demo: bool = True) -> Tuple[Optional[str], Optional[str]]:
    """
    从环境变量加载API密钥
    
    Args:
        demo: 是否为Demo Trading (True) 还是实盘 (False)
    
    Returns:
        Tuple[api_key, api_secret]: API密钥对，如果未设置则返回None
    """
    # 先尝试加载.env文件
    load_env_file()
    
    if demo:
        api_key = os.getenv('BINANCE_DEMO_API_KEY')
        api_secret = os.getenv('BINANCE_DEMO_API_SECRET')
    else:
        api_key = os.getenv('BINANCE_API_KEY')
        api_secret = os.getenv('BINANCE_API_SECRET')
    
    return api_key, api_secret


def validate_api_credentials(demo: bool = True) -> bool:
    """
    验证API密钥是否已配置
    
    Args:
        demo: 是否为Demo Trading
    
    Returns:
        bool: 密钥是否已配置
    """
    api_key, api_secret = load_api_credentials(demo)
    return bool(api_key and api_secret and 
                api_key != 'your_demo_api_key_here' and
                api_key != 'your_api_key_here' and
                api_secret != 'your_demo_api_secret_here' and
                api_secret != 'your_api_secret_here')


def get_trading_config() -> Dict[str, any]:
    """
    从环境变量获取交易配置
    
    Returns:
        Dict: 交易配置字典
    """
    load_env_file()
    
    config = {}
    
    # 交易对和周期
    if os.getenv('TRADING_SYMBOL'):
        config['symbol'] = os.getenv('TRADING_SYMBOL')
    if os.getenv('TRADING_INTERVAL'):
        config['interval'] = os.getenv('TRADING_INTERVAL')
    
    # 交易金额
    if os.getenv('FIRST_BUY_AMOUNT'):
        config['first_buy_amount'] = float(os.getenv('FIRST_BUY_AMOUNT'))
    if os.getenv('ADD_POSITION_AMOUNT'):
        config['add_position_amount'] = float(os.getenv('ADD_POSITION_AMOUNT'))
    
    # 交易次数和阈值
    if os.getenv('MAX_BUY_TIMES'):
        config['max_buy_times'] = int(os.getenv('MAX_BUY_TIMES'))
    if os.getenv('TAKE_PROFIT_PCT'):
        config['take_profit_pct'] = float(os.getenv('TAKE_PROFIT_PCT'))
    if os.getenv('PROB_THRESHOLD'):
        config['prob_threshold'] = float(os.getenv('PROB_THRESHOLD'))
    if os.getenv('MIN_PRICE_DROP'):
        config['min_price_drop'] = float(os.getenv('MIN_PRICE_DROP'))
    
    # 日志级别
    if os.getenv('LOG_LEVEL'):
        config['log_level'] = os.getenv('LOG_LEVEL')
    
    return config


def get_log_level() -> str:
    """
    获取日志级别
    
    Returns:
        str: 日志级别 (DEBUG, INFO, WARNING, ERROR)
    """
    load_env_file()
    return os.getenv('LOG_LEVEL', 'INFO')


def get_env_value(key: str, default: any = None) -> any:
    """
    获取环境变量值
    
    Args:
        key: 环境变量名
        default: 默认值
    
    Returns:
        环境变量值或默认值
    """
    load_env_file()
    return os.getenv(key, default)
