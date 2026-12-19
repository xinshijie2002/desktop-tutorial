"""
币安现货DCA量化交易系统
"""

__version__ = "1.0.0"
__author__ = "量化交易团队"

from .data_downloader import BinanceDataDownloader
from .feature_engineering import FeatureEngineering
from .label_generator import LabelGenerator
from .model import TradingModel
from .backtester_dca import DCABacktester
from .trader_dca import DCATrader
from .utils import load_config, setup_logger
from .websocket_stream import BinanceWebSocket
from .demo_trader import DemoTrader
from .env_loader import (
    load_env,
    get_demo_api_key,
    get_demo_api_secret,
    validate_demo_credentials
)

__all__ = [
    'BinanceDataDownloader',
    'FeatureEngineering',
    'LabelGenerator',
    'TradingModel',
    'DCABacktester',
    'DCATrader',
    'load_config',
    'setup_logger',
    'BinanceWebSocket',
    'DemoTrader',
    'load_env',
    'get_demo_api_key',
    'get_demo_api_secret',
    'validate_demo_credentials'
]
