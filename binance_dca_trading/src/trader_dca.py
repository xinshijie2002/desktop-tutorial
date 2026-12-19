"""
DCA实盘交易模块
"""

import pandas as pd
import numpy as np
from datetime import datetime
import time
from binance.client import Client
from binance.exceptions import BinanceAPIException
from typing import Dict, Optional
from loguru import logger


class DCATrader:
    """DCA实盘交易系统"""
    
    def __init__(self, api_key: str, api_secret: str, config: dict, 
                 use_testnet: bool = True):
        """
        初始化交易器
        
        参数:
            api_key: 币安API Key
            api_secret: 币安API Secret
            config: 配置字典
            use_testnet: 是否使用测试网络
        """
        # 初始化币安客户端
        if use_testnet:
            self.client = Client(api_key, api_secret, testnet=True)
            logger.info("使用币安测试网络")
        else:
            self.client = Client(api_key, api_secret)
            logger.warning("使用币安主网 - 请谨慎操作！")
        
        self.config = config
        dca_config = config.get('dca_trading', {})
        live_config = config.get('live_trading', {})
        
        # DCA策略参数
        self.max_buy_times = dca_config.get('max_buy_times', 5)
        self.first_buy_amount = dca_config.get('first_buy_amount', 2000)
        self.add_position_amount = dca_config.get('add_position_amount', 2000)
        self.prob_threshold = dca_config.get('prob_threshold', 0.6)
        self.min_price_drop = dca_config.get('min_price_drop', 0.02)
        self.allow_profit_buy = dca_config.get('allow_profit_buy', False)
        self.take_profit_pct = dca_config.get('take_profit_pct', 0.03)
        
        # 实盘配置
        self.symbol = live_config.get('symbol', 'BTCUSDT')
        self.min_order_amount = live_config.get('min_order_amount', 10)
        self.max_daily_trades = live_config.get('max_daily_trades', 10)
        
        # 交易状态
        self.position = 0  # 持仓数量
        self.avg_cost = 0  # 平均成本
        self.buy_times = 0  # 买入次数
        self.last_buy_price = 0  # 上次买入价格
        self.trades_today = 0  # 今日交易次数
        self.last_trade_date = None  # 上次交易日期
        
        logger.info(f"交易对: {self.symbol}")
        logger.info(f"最大买入次数: {self.max_buy_times}")
        logger.info(f"首次买入金额: ${self.first_buy_amount}")
        logger.info(f"止盈百分比: {self.take_profit_pct*100}%")
    
    def get_current_price(self) -> float:
        """获取当前价格"""
        try:
            ticker = self.client.get_symbol_ticker(symbol=self.symbol)
            return float(ticker['price'])
        except Exception as e:
            logger.error(f"获取价格失败: {e}")
            return 0.0
    
    def get_account_balance(self, asset: str = 'USDT') -> float:
        """获取账户余额"""
        try:
            balance = self.client.get_asset_balance(asset=asset)
            return float(balance['free'])
        except Exception as e:
            logger.error(f"获取余额失败: {e}")
            return 0.0
    
    def get_position_quantity(self, asset: str = 'BTC') -> float:
        """获取持仓数量"""
        try:
            balance = self.client.get_asset_balance(asset=asset)
            return float(balance['free'])
        except Exception as e:
            logger.error(f"获取持仓失败: {e}")
            return 0.0
    
    def place_market_buy(self, amount: float) -> Optional[Dict]:
        """
        市价买入
        
        参数:
            amount: 买入金额(USDT)
        
        返回:
            订单信息
        """
        try:
            # 检查最小订单金额
            if amount < self.min_order_amount:
                logger.warning(f"订单金额 ${amount} 小于最小金额 ${self.min_order_amount}")
                return None
            
            # 下单
            order = self.client.order_market_buy(
                symbol=self.symbol,
                quoteOrderQty=amount
            )
            
            logger.info(f"买入成功: {order}")
            return order
            
        except BinanceAPIException as e:
            logger.error(f"买入失败: {e}")
            return None
    
    def place_market_sell(self, quantity: float) -> Optional[Dict]:
        """
        市价卖出
        
        参数:
            quantity: 卖出数量
        
        返回:
            订单信息
        """
        try:
            # 下单
            order = self.client.order_market_sell(
                symbol=self.symbol,
                quantity=quantity
            )
            
            logger.info(f"卖出成功: {order}")
            return order
            
        except BinanceAPIException as e:
            logger.error(f"卖出失败: {e}")
            return None
    
    def check_daily_limit(self) -> bool:
        """检查每日交易次数限制"""
        today = datetime.now().date()
        
        if self.last_trade_date != today:
            self.trades_today = 0
            self.last_trade_date = today
        
        return self.trades_today < self.max_daily_trades
    
    def execute_buy(self, price: float, amount: float, reason: str = ''):
        """
        执行买入逻辑
        
        参数:
            price: 当前价格
            amount: 买入金额
            reason: 买入原因
        """
        # 检查每日交易限制
        if not self.check_daily_limit():
            logger.warning("已达到每日最大交易次数")
            return
        
        # 检查资金
        balance = self.get_account_balance('USDT')
        if balance < amount:
            logger.warning(f"资金不足: 需要 ${amount}, 可用 ${balance}")
            return
        
        # 下单
        order = self.place_market_buy(amount)
        if not order:
            return
        
        # 更新状态
        executed_qty = float(order.get('executedQty', 0))
        executed_price = float(order.get('fills', [{}])[0].get('price', price))
        
        # 更新持仓成本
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
        self.trades_today += 1
        
        logger.info(f"[买入] 价格: ${executed_price:.2f} | 数量: {executed_qty:.6f} | "
                   f"金额: ${amount:.2f} | 成本: ${self.avg_cost:.2f} | "
                   f"次数: {self.buy_times} | 原因: {reason}")
    
    def execute_sell(self, price: float, quantity: float, reason: str = ''):
        """
        执行卖出逻辑
        
        参数:
            price: 当前价格
            quantity: 卖出数量
            reason: 卖出原因
        """
        # 检查每日交易限制
        if not self.check_daily_limit():
            logger.warning("已达到每日最大交易次数")
            return
        
        # 检查持仓
        if self.position == 0 or quantity > self.position:
            logger.warning(f"持仓不足: 需要 {quantity}, 可用 {self.position}")
            return
        
        # 下单
        order = self.place_market_sell(quantity)
        if not order:
            return
        
        # 计算盈亏
        executed_qty = float(order.get('executedQty', 0))
        executed_price = float(order.get('fills', [{}])[0].get('price', price))
        profit = executed_qty * (executed_price - self.avg_cost)
        profit_pct = (executed_price - self.avg_cost) / self.avg_cost * 100
        
        # 更新状态
        self.position -= executed_qty
        self.trades_today += 1
        
        # 如果全部卖出，重置状态
        if self.position < 0.0001:
            self.position = 0
            self.avg_cost = 0
            self.buy_times = 0
            self.last_buy_price = 0
        
        logger.info(f"[卖出] 价格: ${executed_price:.2f} | 数量: {executed_qty:.6f} | "
                   f"盈亏: ${profit:.2f} ({profit_pct:.2f}%) | 原因: {reason}")
    
    def check_signals(self, prediction: int, prob_target: float):
        """
        检查交易信号并执行
        
        参数:
            prediction: 模型预测类别
            prob_target: 目标上涨概率
        """
        current_price = self.get_current_price()
        if current_price == 0:
            return
        
        logger.info(f"\n当前价格: ${current_price:.2f}")
        logger.info(f"预测类别: {prediction} | 目标概率: {prob_target:.4f}")
        logger.info(f"持仓: {self.position:.6f} | 成本: ${self.avg_cost:.2f} | 次数: {self.buy_times}")
        
        # 检查卖出条件（止盈）
        if self.position > 0:
            profit_pct = (current_price - self.avg_cost) / self.avg_cost
            logger.info(f"当前盈亏: {profit_pct*100:.2f}%")
            
            if profit_pct >= self.take_profit_pct:
                logger.info("触发止盈条件！")
                self.execute_sell(current_price, self.position, reason='止盈')
                return
        
        # 检查买入条件
        if prediction == 2 and prob_target > self.prob_threshold:
            logger.info("模型信号: 目标上涨")
            
            # 情况1: 空仓，首次买入
            if self.position == 0:
                logger.info("准备首次买入")
                self.execute_buy(current_price, self.first_buy_amount, reason='首次买入')
            
            # 情况2: 持仓，检查加仓条件
            elif self.buy_times < self.max_buy_times:
                is_profit = current_price >= self.avg_cost
                
                if is_profit:
                    if self.allow_profit_buy:
                        logger.info("浮盈状态，但允许买入")
                        self.execute_buy(current_price, self.add_position_amount, reason='浮盈加仓')
                    else:
                        logger.info("浮盈状态，不买入（DCA策略）")
                else:
                    # 检查价格下跌幅度
                    price_drop = (self.last_buy_price - current_price) / self.last_buy_price
                    logger.info(f"相对上次买入价下跌: {price_drop*100:.2f}%")
                    
                    if price_drop >= self.min_price_drop:
                        logger.info("符合加仓条件")
                        self.execute_buy(current_price, self.add_position_amount, reason='加仓')
                    else:
                        logger.info(f"下跌幅度不足（需要 {self.min_price_drop*100}%）")
            else:
                logger.info(f"已达到最大买入次数 ({self.max_buy_times})")
        else:
            logger.info("无买入信号")
    
    def run_loop(self, model, feature_engineering, update_interval: int = 60):
        """
        运行实盘交易循环
        
        参数:
            model: 训练好的模型
            feature_engineering: 特征工程对象
            update_interval: 更新间隔（秒）
        """
        logger.info(f"\n{'='*60}")
        logger.info("开始实盘DCA交易")
        logger.info(f"{'='*60}\n")
        
        # 加载历史数据用于计算特征
        from .data_downloader import BinanceDataDownloader
        downloader = BinanceDataDownloader(self.client.API_KEY, self.client.API_SECRET)
        
        while True:
            try:
                logger.info(f"\n[{datetime.now()}] 更新信号...")
                
                # 下载最新数据
                df = downloader.download_klines(
                    symbol=self.symbol,
                    interval=self.config.get('live_trading', ).get('interval', '15m'),
                    days=30  # 最近30天数据用于计算指标
                )
                
                if df.empty:
                    logger.warning("无法获取数据")
                    time.sleep(update_interval)
                    continue
                
                # 计算特征
                df = feature_engineering.calculate_all_features(df)
                feature_cols = feature_engineering.get_feature_columns(df)
                
                # 获取最新一行数据
                latest_data = df[feature_cols].iloc[-1:].dropna(axis=1)
                
                # 预测
                prediction = model.predict(latest_data)[0]
                probabilities = model.predict_proba(latest_data)[0]
                prob_target = probabilities[2]
                
                # 检查信号并执行
                self.check_signals(prediction, prob_target)
                
                # 等待下次更新
                logger.info(f"\n等待 {update_interval} 秒后更新...")
                time.sleep(update_interval)
                
            except KeyboardInterrupt:
                logger.info("\n收到停止信号，退出交易循环")
                break
            except Exception as e:
                logger.error(f"发生错误: {e}")
                time.sleep(update_interval)
                continue
        
        logger.info(f"\n{'='*60}")
        logger.info("实盘交易已停止")
        logger.info(f"{'='*60}\n")
