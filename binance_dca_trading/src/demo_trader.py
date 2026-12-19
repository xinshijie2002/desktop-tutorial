"""
币安现货模拟交易系统（Demo Mode + WebSocket）
- 使用币安Demo Trading模拟交易
- WebSocket实时数据，极低延迟
- 完整的DCA策略实现
"""

import sys
import os
import time
from datetime import datetime, timedelta
from typing import Dict, Optional
from binance.client import Client
from binance.exceptions import BinanceAPIException
from loguru import logger
import pandas as pd
import numpy as np

from .websocket_stream import BinanceWebSocket
from .feature_engineering import FeatureEngineering


class DemoTrader:
    """币安模拟交易系统（优化版）"""
    
    def __init__(self, api_key: str, api_secret: str, config: dict):
        """
        初始化模拟交易器
        
        参数:
            api_key: 币安Demo Trading API Key
            api_secret: 币安Demo Trading API Secret
            config: 配置字典
        """
        # 初始化币安Demo Trading客户端
        # Demo Trading API: demo-api.binance.com (需要单独申请API密钥)
        # 注意：testnet=False，然后手动设置Demo API URL
        self.client = Client(api_key, api_secret, testnet=False)
        
        # 手动设置Demo Trading的API端点
        self.client.API_URL = 'https://demo-api.binance.com/api'
        
        self.config = config
        
        # DCA策略参数
        dca_config = config.get('dca_trading', {})
        self.max_buy_times = dca_config.get('max_buy_times', 5)
        self.first_buy_amount = dca_config.get('first_buy_amount', 2000)
        self.add_position_amount = dca_config.get('add_position_amount', 2000)
        self.prob_threshold = dca_config.get('prob_threshold', 0.6)
        self.min_price_drop = dca_config.get('min_price_drop', 0.02)
        self.allow_profit_buy = dca_config.get('allow_profit_buy', False)
        self.take_profit_pct = dca_config.get('take_profit_pct', 0.03)
        
        # 实盘配置
        live_config = config.get('live_trading', {})
        self.symbol = live_config.get('symbol', 'BTCUSDT')
        self.interval = live_config.get('interval', '5m')
        self.min_order_amount = live_config.get('min_order_amount', 10)
        
        # 交易状态
        self.position = 0  # 持仓数量
        self.avg_cost = 0  # 平均成本
        self.buy_times = 0  # 买入次数
        self.last_buy_price = 0  # 上次买入价格
        
        # WebSocket
        self.ws = None
        self.latest_kline = None
        
        # 特征工程
        self.feature_engineering = None
        self.model = None
        
        # 历史K线缓存（用于计算特征）
        self.kline_buffer = []
        self.buffer_size = 1000   # 保留最近1000根K线（EMA类指标需要足够预热）
        self.min_bars = 200       # 至少200根才开始预测（MA90斜率需约110根）
        self._last_open_ms = None # 最后一根K线开盘时间(ms)，用于去重
        
        logger.info("=" * 60)
        logger.info("Binance Demo Trader Initialized")
        logger.info("=" * 60)
        logger.info(f"Mode: Demo Trading (Spot)")
        logger.info(f"API Endpoint: https://demo-api.binance.com/api")
        logger.info(f"WS Endpoint: wss://demo-stream.binance.com/ws")
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Interval: {self.interval}")
        logger.info(f"Max buy times: {self.max_buy_times}")
        logger.info(f"Take profit: {self.take_profit_pct * 100}%")
        
        # 验证连接
        self._test_connection()
    
    def _test_connection(self):
        """测试API连接"""
        try:
            # 测试连接
            self.client.ping()
            logger.info("✓ Demo Trading connection successful")
            
            # 获取账户信息
            account = self.client.get_account()
            logger.info("✓ Account retrieved")
            
            # 显示余额
            usdt_balance = self.get_balance('USDT')
            logger.info(f"USDT Balance: {usdt_balance:,.8g}")
            
            # 获取当前仓位
            asset = self.symbol.replace('USDT', '')
            position = self.get_balance(asset)
            if position > 0:
                self.position = position
                logger.info(f"{asset} Position: {position:.8f}")
            
        except BinanceAPIException as e:
            logger.error(f"API connection failed: {e}")
            logger.error("Please check your Binance Demo Trading API keys")
            raise
    
    def get_balance(self, asset: str = 'USDT') -> float:
        """获取账户余额"""
        try:
            balance = self.client.get_asset_balance(asset=asset)
            return float(balance['free']) if balance else 0.0
        except Exception as e:
            logger.error(f"Error getting balance: {e}")
            return 0.0
    
    def get_current_price(self) -> float:
        """获取当前价格"""
        try:
            ticker = self.client.get_symbol_ticker(symbol=self.symbol)
            return float(ticker['price'])
        except Exception as e:
            logger.error(f"Error getting price: {e}")
            return 0.0
    
    def place_market_buy(self, amount: float) -> Optional[Dict]:
        """
        市价买入
        
        参数:
            amount: 买入金额(USDT)
        """
        try:
            if amount < self.min_order_amount:
                logger.warning(f"Order amount ${amount} < minimum ${self.min_order_amount}")
                return None
            
            # 下市价单
            order = self.client.order_market_buy(
                symbol=self.symbol,
                quoteOrderQty=amount
            )
            
            logger.info(f"✓ Buy order executed: {order}")
            return order
            
        except BinanceAPIException as e:
            logger.error(f"Buy order failed: {e}")
            return None
    
    def place_market_sell(self, quantity: float) -> Optional[Dict]:
        """
        市价卖出
        
        参数:
            quantity: 卖出数量
        """
        try:
            # 下市价单
            order = self.client.order_market_sell(
                symbol=self.symbol,
                quantity=quantity
            )
            
            logger.info(f"✓ Sell order executed: {order}")
            return order
            
        except BinanceAPIException as e:
            logger.error(f"Sell order failed: {e}")
            return None
    
    def on_kline_close(self, kline: Dict):
        """
        K线收盘回调（核心交易逻辑）
        
        每根K线收盘时触发，延迟 < 100ms
        """
        logger.info("\n" + "=" * 60)
        logger.info(f"Kline Closed: {kline.get('symbol', '')} {kline['timestamp']}")
        logger.info(f"OHLCV: {kline['open']:.8g} / {kline['high']:.8g} / "
                   f"{kline['low']:.8g} / {kline['close']:.8g} / {kline['volume']:.4f}")
        
        current_price = kline['close']
        
        # 数据校验：交易对必须一致
        
        # 更新K线缓存
        self._update_kline_buffer(kline)
        
        # 检查是否有足够数据计算特征
        if len(self.kline_buffer) < self.min_bars:
            logger.info(f"Buffering data... {len(self.kline_buffer)}/{self.min_bars}")
            return
        
        # 计算技术指标特征
        try:
            df = pd.DataFrame(self.kline_buffer)
            df = self.feature_engineering.calculate_all_features(df)
            
            # 使用模型训练时的特征列，保证列一致
            latest_features = df[self.model.feature_columns].iloc[-1:]
            
            nan_cols = latest_features.columns[latest_features.isna().any()].tolist()
            if nan_cols:
                logger.warning(f"Features not ready (NaN in {len(nan_cols)} columns, e.g. {nan_cols[:3]})")
                return
            
            # 模型预测
            prediction = self.model.predict(latest_features)[0]
            probabilities = self.model.predict_proba(latest_features)[0]
            
            logger.info(f"Prediction: Class {prediction} | Probs: {probabilities}")
            
            # 执行交易逻辑
            self._execute_trading_logic(current_price, prediction, probabilities[2])
            
        except Exception as e:
            logger.error(f"Error in trading logic: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    def _update_kline_buffer(self, kline: Dict):
        """更新K线缓存（按开盘时间去重，避免预加载与WebSocket重复）"""
        open_ms = kline.get('open_time')
        
        kline_data = {
            'datetime': kline['timestamp'],
            'timestamp': kline['timestamp'],
            'open': kline['open'],
            'high': kline['high'],
            'low': kline['low'],
            'close': kline['close'],
            'volume': kline['volume']
        }
        
        if open_ms is not None and self._last_open_ms is not None:
            if open_ms < self._last_open_ms:
                return  # 旧K线，忽略
            if open_ms == self._last_open_ms:
                self.kline_buffer[-1] = kline_data  # 同一根K线，覆盖
                return
        
        self.kline_buffer.append(kline_data)
        if open_ms is not None:
            self._last_open_ms = open_ms
        
        # 保持缓存大小
        if len(self.kline_buffer) > self.buffer_size:
            self.kline_buffer.pop(0)
    
    def preload_history(self):
        """
        启动时预加载历史K线，避免等待
        优先使用Demo REST接口，失败则回退到币安公共行情接口（行情数据相同，无需密钥）
        """
        limit = self.buffer_size
        logger.info(f"Preloading {limit} historical klines...")
        
        klines = None
        try:
            klines = self.client.get_klines(symbol=self.symbol, interval=self.interval, limit=limit)
            logger.info("✓ Klines loaded from demo-api.binance.com")
        except Exception as e:
            logger.warning(f"Demo klines endpoint failed: {e}, falling back to public market data")
            try:
                import requests
                resp = requests.get(
                    'https://api.binance.com/api/v3/klines',
                    params={'symbol': self.symbol, 'interval': self.interval, 'limit': limit},
                    timeout=10
                )
                resp.raise_for_status()
                klines = resp.json()
                logger.info("✓ Klines loaded from api.binance.com (public)")
            except Exception as e2:
                logger.error(f"Failed to preload history: {e2}")
                return
        
        now_ms = int(time.time() * 1000)
        loaded = 0
        for k in klines:
            # 跳过未收盘的K线（close_time 在未来）
            if int(k[6]) > now_ms:
                continue
            self._update_kline_buffer({
                'open_time': int(k[0]),
                'timestamp': datetime.fromtimestamp(int(k[0]) / 1000),
                'open': float(k[1]),
                'high': float(k[2]),
                'low': float(k[3]),
                'close': float(k[4]),
                'volume': float(k[5]),
            })
            loaded += 1
        
        logger.info(f"✓ Preloaded {loaded} closed klines, buffer size: {len(self.kline_buffer)}")
        if self.kline_buffer:
            logger.info(f"  Range: {self.kline_buffer[0]['datetime']} -> {self.kline_buffer[-1]['datetime']}")
            logger.info(f"  Last close: {self.kline_buffer[-1]['close']:.8g} | "
                        f"REST ticker {self.symbol}: {self.get_current_price():.8g}")
    
    def _execute_trading_logic(self, price: float, prediction: int, prob_target: float):
        """
        执行DCA交易逻辑
        
        参数:
            price: 当前价格
            prediction: 预测类别
            prob_target: 目标上涨概率
        """
        logger.info("-" * 60)
        logger.info("Trading Status:")
        logger.info(f"  Current Price: ${price:.8g}")
        logger.info(f"  Position: {self.position:.6f}")
        logger.info(f"  Avg Cost: ${self.avg_cost:.8g}")
        logger.info(f"  Buy Times: {self.buy_times}/{self.max_buy_times}")
        
        # 检查卖出条件（止盈）
        if self.position > 0:
            profit_pct = (price - self.avg_cost) / self.avg_cost
            logger.info(f"  P&L: {profit_pct * 100:.2f}%")
            
            if profit_pct >= self.take_profit_pct:
                logger.info(f"✓ Take Profit triggered!")
                self._execute_sell(price, self.position, reason='Take Profit')
                return
        
        # 检查买入条件
        if prediction == 2 and prob_target > self.prob_threshold:
            logger.info(f"✓ Buy Signal: Class 2 with prob {prob_target:.4f}")
            
            # 情况1: 空仓，首次买入
            if self.position == 0:
                logger.info("→ First buy")
                self._execute_buy(price, self.first_buy_amount, reason='First Buy')
            
            # 情况2: 持仓，检查加仓条件
            elif self.buy_times < self.max_buy_times:
                is_profit = price >= self.avg_cost
                
                if is_profit:
                    if self.allow_profit_buy:
                        logger.info("→ Profit state, but allow_profit_buy=True")
                        self._execute_buy(price, self.add_position_amount, reason='Profit Buy')
                    else:
                        logger.info("→ Profit state, skip (DCA strategy)")
                else:
                    # 检查价格下跌幅度
                    price_drop = (self.last_buy_price - price) / self.last_buy_price
                    logger.info(f"  Price drop: {price_drop * 100:.2f}%")
                    
                    if price_drop >= self.min_price_drop:
                        logger.info("→ Add position (price dropped enough)")
                        self._execute_buy(price, self.add_position_amount, reason='Add Position')
                    else:
                        logger.info(f"→ Skip (need {self.min_price_drop * 100}% drop)")
            else:
                logger.info(f"→ Skip (max buy times reached)")
        else:
            logger.info("✗ No buy signal")
    
    def _execute_buy(self, price: float, amount: float, reason: str = ''):
        """执行买入"""
        # 检查资金
        balance = self.get_balance('USDT')
        if balance < amount:
            logger.warning(f"Insufficient balance: ${balance:.8g} < ${amount:.8g}")
            return
        
        # 下单
        order = self.place_market_buy(amount)
        if not order:
            return
        
        # 更新状态
        executed_qty = float(order.get('executedQty', 0))
        executed_price = float(order.get('fills', [{}])[0].get('price', price))
        
        # 更新平均成本
        if self.position == 0:
            self.avg_cost = executed_price
        else:
            total_cost = self.position * self.avg_cost + executed_qty * executed_price
            self.position += executed_qty
            self.avg_cost = total_cost / self.position
            self.position -= executed_qty
        
        self.position += executed_qty
        self.buy_times += 1
        self.last_buy_price = executed_price
        
        logger.info("=" * 60)
        logger.info(f"✓ BUY EXECUTED")
        logger.info(f"  Reason: {reason}")
        logger.info(f"  Price: ${executed_price:.8g}")
        logger.info(f"  Quantity: {executed_qty:.6f}")
        logger.info(f"  Amount: ${amount:.8g}")
        logger.info(f"  New Avg Cost: ${self.avg_cost:.8g}")
        logger.info(f"  Total Position: {self.position:.6f}")
        logger.info(f"  Buy Times: {self.buy_times}")
        logger.info("=" * 60)
    
    def _execute_sell(self, price: float, quantity: float, reason: str = ''):
        """执行卖出"""
        # 下单
        order = self.place_market_sell(quantity)
        if not order:
            return
        
        # 计算盈亏
        executed_qty = float(order.get('executedQty', 0))
        executed_price = float(order.get('fills', [{}])[0].get('price', price))
        profit = executed_qty * (executed_price - self.avg_cost)
        profit_pct = (executed_price - self.avg_cost) / self.avg_cost * 100
        
        logger.info("=" * 60)
        logger.info(f"✓ SELL EXECUTED")
        logger.info(f"  Reason: {reason}")
        logger.info(f"  Price: ${executed_price:.8g}")
        logger.info(f"  Quantity: {executed_qty:.6f}")
        logger.info(f"  Profit: ${profit:.2f} ({profit_pct:.2f}%)")
        logger.info("=" * 60)
        
        # 重置状态
        self.position = 0
        self.avg_cost = 0
        self.buy_times = 0
        self.last_buy_price = 0
    
    def load_model(self, model_path: str):
        """加载训练好的模型"""
        from .model import TradingModel
        
        logger.info(f"Loading model: {model_path}")
        self.model = TradingModel(self.config)
        self.model.load(model_path)
        logger.info("✓ Model loaded")
    
    def initialize_features(self):
        """初始化特征工程"""
        logger.info("Initializing feature engineering...")
        self.feature_engineering = FeatureEngineering(self.config)
        logger.info("✓ Feature engineering initialized")
    
    def start_websocket(self):
        """启动WebSocket数据流"""
        logger.info("Starting WebSocket...")
        
        # 创建WebSocket连接（使用Demo Mode）
        self.ws = BinanceWebSocket(
            symbol=self.symbol.lower(),
            interval=self.interval,
            demo_mode=True  # 使用Demo Trading WebSocket
        )
        
        # 设置K线收盘回调
        self.ws.set_kline_close_callback(self.on_kline_close)
        
        # 启动
        self.ws.start()
        
        logger.info("✓ WebSocket started")
        logger.info(f"  Listening to {self.symbol}@kline_{self.interval}")
        logger.info(f"  WebSocket: wss://demo-stream.binance.com/ws")
    
    def stop(self):
        """停止交易"""
        logger.info("Stopping trader...")
        
        if self.ws:
            self.ws.stop()
        
        logger.info("✓ Trader stopped")
    
    def run(self):
        """运行交易循环"""
        logger.info("\n" + "=" * 60)
        logger.info("Demo Trading Started")
        logger.info("=" * 60)
        logger.info("Mode: Real-time WebSocket (Low Latency)")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 60 + "\n")
        
        # 预加载历史K线
        self.preload_history()
        
        # 启动WebSocket
        self.start_websocket()
        
        try:
            # 保持运行
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\nReceived stop signal")
        finally:
            self.stop()
