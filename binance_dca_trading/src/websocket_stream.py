"""
币安WebSocket数据流
实时获取K线数据，大幅降低延迟
"""

import json
import threading
import time
from datetime import datetime
from typing import Callable, Dict, Optional
import websocket
import pandas as pd
from loguru import logger


class BinanceWebSocket:
    """币安WebSocket K线数据流"""
    
    def __init__(self, symbol: str, interval: str, demo_mode: bool = True):
        """
        初始化WebSocket连接
        
        参数:
            symbol: 交易对，如 'btcusdt'
            interval: K线周期，如 '5m', '15m', '1h'
            demo_mode: 是否使用模拟交易（Demo Mode）
        """
        self.symbol = symbol.lower()
        self.interval = interval
        self.demo_mode = demo_mode
        
        # WebSocket URL
        if demo_mode:
            # 币安Demo Trading WebSocket
            self.ws_url = f"wss://demo-stream.binance.com/ws/{self.symbol}@kline_{interval}"
        else:
            # 币安主网 WebSocket
            self.ws_url = f"wss://stream.binance.com:9443/ws/{self.symbol}@kline_{interval}"
        
        self.ws = None
        self.thread = None
        self.running = False
        
        # 回调函数
        self.on_kline_callback = None
        self.on_kline_close_callback = None
        
        # 最新K线数据
        self.latest_kline = None
        self.kline_history = []
        
        logger.info(f"WebSocket initialized: {self.symbol} {self.interval}")
        logger.info(f"Mode: {'Demo Trading (Spot)' if demo_mode else 'Live Trading'}")
        logger.info(f"URL: {self.ws_url}")
    
    def on_message(self, ws, message):
        """处理接收到的消息"""
        try:
            data = json.loads(message)
            
            if 'k' in data:
                kline = data['k']
                
                # 解析K线数据
                kline_data = {
                    'symbol': kline.get('s', ''),
                    'open_time': int(kline['t']),
                    'timestamp': datetime.fromtimestamp(kline['t'] / 1000),
                    'open': float(kline['o']),
                    'high': float(kline['h']),
                    'low': float(kline['l']),
                    'close': float(kline['c']),
                    'volume': float(kline['v']),
                    'is_closed': kline['x']  # K线是否已收盘
                }
                
                self.latest_kline = kline_data
                
                # 调用回调函数
                if self.on_kline_callback:
                    self.on_kline_callback(kline_data)
                
                # 如果K线收盘，触发收盘回调
                if kline_data['is_closed'] and self.on_kline_close_callback:
                    self.on_kline_close_callback(kline_data)
                    logger.info(f"Kline closed: {kline_data['symbol']} {kline_data['timestamp']} | "
                               f"O:{kline_data['open']:.8g} H:{kline_data['high']:.8g} "
                               f"L:{kline_data['low']:.8g} C:{kline_data['close']:.8g}")
                
        except Exception as e:
            logger.error(f"Error processing message: {e}")
    
    def on_error(self, ws, error):
        """处理错误"""
        logger.error(f"WebSocket error: {error}")
    
    def on_close(self, ws, close_status_code, close_msg):
        """连接关闭"""
        logger.warning(f"WebSocket closed: {close_status_code} - {close_msg}")
        
        # 自动重连
        if self.running:
            logger.info("Attempting to reconnect in 5 seconds...")
            time.sleep(5)
            self.start()
    
    def on_open(self, ws):
        """连接建立"""
        logger.info(f"WebSocket connected: {self.symbol}@kline_{self.interval}")
    
    def set_kline_callback(self, callback: Callable):
        """设置K线更新回调函数"""
        self.on_kline_callback = callback
    
    def set_kline_close_callback(self, callback: Callable):
        """设置K线收盘回调函数"""
        self.on_kline_close_callback = callback
    
    def start(self):
        """启动WebSocket连接"""
        if self.running:
            logger.warning("WebSocket already running")
            return
        
        self.running = True
        
        # 创建WebSocket连接
        self.ws = websocket.WebSocketApp(
            self.ws_url,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close,
            on_open=self.on_open
        )
        
        # 在新线程中运行
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        
        logger.info("WebSocket started")
    
    def _run(self):
        """运行WebSocket"""
        while self.running:
            try:
                self.ws.run_forever()
            except Exception as e:
                logger.error(f"WebSocket run error: {e}")
                if self.running:
                    time.sleep(5)
    
    def stop(self):
        """停止WebSocket连接"""
        logger.info("Stopping WebSocket...")
        self.running = False
        
        if self.ws:
            self.ws.close()
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        
        logger.info("WebSocket stopped")
    
    def get_latest_kline(self) -> Optional[Dict]:
        """获取最新K线数据"""
        return self.latest_kline
    
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.running and self.ws is not None


class MultiStreamWebSocket:
    """多交易对WebSocket数据流"""
    
    def __init__(self, demo_mode: bool = True):
        """
        初始化多流WebSocket
        
        参数:
            demo_mode: 是否使用模拟交易
        """
        self.demo_mode = demo_mode
        self.streams = {}
        
    def subscribe(self, symbol: str, interval: str, 
                 on_kline_callback: Callable = None,
                 on_kline_close_callback: Callable = None):
        """
        订阅交易对K线数据
        
        参数:
            symbol: 交易对
            interval: K线周期
            on_kline_callback: K线更新回调
            on_kline_close_callback: K线收盘回调
        """
        stream_key = f"{symbol}_{interval}"
        
        if stream_key in self.streams:
            logger.warning(f"Already subscribed to {stream_key}")
            return
        
        ws = BinanceWebSocket(symbol, interval, self.demo_mode)
        
        if on_kline_callback:
            ws.set_kline_callback(on_kline_callback)
        if on_kline_close_callback:
            ws.set_kline_close_callback(on_kline_close_callback)
        
        ws.start()
        self.streams[stream_key] = ws
        
        logger.info(f"Subscribed to {stream_key}")
    
    def unsubscribe(self, symbol: str, interval: str):
        """取消订阅"""
        stream_key = f"{symbol}_{interval}"
        
        if stream_key in self.streams:
            self.streams[stream_key].stop()
            del self.streams[stream_key]
            logger.info(f"Unsubscribed from {stream_key}")
    
    def stop_all(self):
        """停止所有流"""
        logger.info("Stopping all WebSocket streams...")
        for stream_key, ws in self.streams.items():
            ws.stop()
        self.streams.clear()
        logger.info("All streams stopped")
    
    def get_latest_kline(self, symbol: str, interval: str) -> Optional[Dict]:
        """获取指定交易对的最新K线"""
        stream_key = f"{symbol}_{interval}"
        if stream_key in self.streams:
            return self.streams[stream_key].get_latest_kline()
        return None


# 测试代码
if __name__ == "__main__":
    def on_kline_update(kline):
        """K线更新回调"""
        print(f"[Update] {kline['timestamp']} | Close: {kline['close']:.8g} | Closed: {kline['is_closed']}")
    
    def on_kline_close(kline):
        """K线收盘回调"""
        print(f"[CLOSED] {kline['timestamp']} | OHLC: {kline['open']:.8g}/{kline['high']:.8g}/{kline['low']:.8g}/{kline['close']:.8g}")
    
    # 创建WebSocket连接
    ws = BinanceWebSocket('btcusdt', '1m', demo_mode=True)
    ws.set_kline_callback(on_kline_update)
    ws.set_kline_close_callback(on_kline_close)
    
    # 启动
    ws.start()
    
    print("WebSocket running... Press Ctrl+C to stop")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
        ws.stop()
