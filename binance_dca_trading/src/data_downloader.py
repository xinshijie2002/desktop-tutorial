"""
币安数据下载器
支持指定时间段下载历史K线数据
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from binance.client import Client
from typing import Optional, List
import time
import os
from loguru import logger


class BinanceDataDownloader:
    """币安数据下载器"""
    
    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None):
        """
        初始化下载器
        
        参数:
            api_key: 币安API Key（可选，下载历史数据不需要）
            api_secret: 币安API Secret（可选）
        """
        self.client = Client(api_key, api_secret) if api_key else Client()
        
    def download_klines(
        self,
        symbol: str,
        interval: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        days: Optional[int] = None,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        下载K线数据
        
        参数:
            symbol: 交易对，如 'BTCUSDT'
            interval: K线周期，如 '15m', '1h', '1d'
            start_date: 开始日期，格式 'YYYY-MM-DD'
            end_date: 结束日期，格式 'YYYY-MM-DD'（默认当前日期）
            days: 或者指定最近N天
            save_path: 保存路径（可选）
        
        返回:
            DataFrame包含OHLCV数据
        """
        # 确定时间范围
        if days:
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=days)
        elif start_date:
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            if end_date:
                end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            else:
                end_dt = datetime.now()
        else:
            # 默认下载最近365天
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=365)
        
        logger.info(f"开始下载 {symbol} {interval} 数据")
        logger.info(f"时间范围: {start_dt.strftime('%Y-%m-%d')} 至 {end_dt.strftime('%Y-%m-%d')}")
        
        # 转换为毫秒时间戳
        start_ts = int(start_dt.timestamp() * 1000)
        end_ts = int(end_dt.timestamp() * 1000)
        
        # 分批下载（币安API限制每次最多1000条）
        all_klines = []
        current_ts = start_ts
        batch_count = 0
        
        while current_ts < end_ts:
            try:
                # 下载一批数据
                klines = self.client.get_klines(
                    symbol=symbol,
                    interval=interval,
                    startTime=current_ts,
                    endTime=end_ts,
                    limit=1000
                )
                
                if not klines:
                    break
                
                all_klines.extend(klines)
                batch_count += 1
                
                # 更新时间戳到最后一条的时间
                current_ts = klines[-1][0] + 1
                
                logger.info(f"已下载 {len(all_klines)} 条数据（批次 {batch_count}）")
                
                # 避免请求过快
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"下载数据出错: {e}")
                time.sleep(2)
                continue
        
        if not all_klines:
            logger.error("未下载到任何数据")
            return pd.DataFrame()
        
        # 转换为DataFrame
        df = pd.DataFrame(all_klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        # 数据类型转换
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['datetime'] = df['timestamp']
        
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        # 只保留需要的列
        df = df[['datetime', 'timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        # 去重并排序
        df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"下载完成！总计 {len(df)} 条数据")
        logger.info(f"时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")
        
        # 保存到文件
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False)
            logger.info(f"数据已保存到: {save_path}")
        
        return df
    
    def get_latest_price(self, symbol: str) -> float:
        """
        获取最新价格
        
        参数:
            symbol: 交易对
        
        返回:
            最新价格
        """
        try:
            ticker = self.client.get_symbol_ticker(symbol=symbol)
            return float(ticker['price'])
        except Exception as e:
            logger.error(f"获取最新价格失败: {e}")
            return 0.0
    
    def get_account_balance(self, asset: str = 'USDT') -> float:
        """
        获取账户余额
        
        参数:
            asset: 资产类型
        
        返回:
            余额
        """
        try:
            balance = self.client.get_asset_balance(asset=asset)
            return float(balance['free'])
        except Exception as e:
            logger.error(f"获取账户余额失败: {e}")
            return 0.0
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        验证交易对是否有效
        
        参数:
            symbol: 交易对
        
        返回:
            是否有效
        """
        try:
            info = self.client.get_symbol_info(symbol)
            return info is not None
        except:
            return False


def main():
    """测试函数"""
    downloader = BinanceDataDownloader()
    
    # 测试下载数据
    df = downloader.download_klines(
        symbol='BTCUSDT',
        interval='15m',
        days=30,
        save_path='data/raw/BTCUSDT_15m_test.csv'
    )
    
    print(df.head())
    print(df.tail())
    print(f"\n数据形状: {df.shape}")


if __name__ == "__main__":
    main()
