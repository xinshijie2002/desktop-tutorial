"""
DCA回测系统
支持指定时间段回测
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger


class DCABacktester:
    """DCA策略回测系统"""
    
    def __init__(self, config: dict):
        """
        初始化回测器
        
        参数:
            config: 配置字典
        """
        self.config = config
        dca_config = config.get('dca_trading', {})
        
        self.initial_capital = dca_config.get('initial_capital', 10000)
        self.fee_rate = dca_config.get('fee_rate', 0.001)
        self.max_buy_times = dca_config.get('max_buy_times', 5)
        self.first_buy_amount = dca_config.get('first_buy_amount', 2000)
        self.add_position_amount = dca_config.get('add_position_amount', 2000)
        self.prob_threshold = dca_config.get('prob_threshold', 0.6)
        self.min_price_drop = dca_config.get('min_price_drop', 0.02)
        self.allow_profit_buy = dca_config.get('allow_profit_buy', False)
        self.take_profit_pct = dca_config.get('take_profit_pct', 0.03)
        self.sell_all_positions = dca_config.get('sell_all_positions', True)
        
        # 回测状态
        self.reset()
        
    def reset(self):
        """重置回测状态"""
        self.cash = self.initial_capital
        self.position = 0  # 持仓数量
        self.avg_cost = 0  # 平均成本
        self.buy_times = 0  # 买入次数
        self.last_buy_price = 0  # 上次买入价格
        self.trades = []  # 交易记录
        self.equity_curve = []  # 资金曲线
        
    def run_backtest(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Dict:
        """
        运行DCA回测
        
        参数:
            df: 原始数据DataFrame
            predictions: 模型预测类别
            probabilities: 模型预测概率
            start_date: 回测开始日期（可选）
            end_date: 回测结束日期（可选）
        
        返回:
            回测结果字典
        """
        df = df.copy()
        df['prediction'] = predictions
        df['prob_class_0'] = probabilities[:, 0]
        df['prob_class_1'] = probabilities[:, 1]
        df['prob_class_2'] = probabilities[:, 2]
        
        # 筛选时间段
        if start_date:
            df = df[df['datetime'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['datetime'] <= pd.to_datetime(end_date)]
        
        if len(df) == 0:
            logger.error("指定时间段内没有数据")
            return {}
        
        logger.info(f"\n{'='*60}")
        logger.info(f"DCA回测")
        logger.info(f"{'='*60}")
        logger.info(f"回测时间: {df['datetime'].min()} 至 {df['datetime'].max()}")
        logger.info(f"数据条数: {len(df):,}")
        logger.info(f"初始资金: ${self.initial_capital:,.2f}")
        logger.info(f"最大买入次数: {self.max_buy_times}")
        logger.info(f"止盈百分比: {self.take_profit_pct*100:.2f}%")
        logger.info(f"{'='*60}\n")
        
        # 重置状态
        self.reset()
        
        # 逐行回测
        for idx, row in df.iterrows():
            current_price = row['close']
            current_time = row['datetime']
            prediction = row['prediction']
            prob_target = row['prob_class_2']
            
            # 记录资金曲线
            total_value = self.cash + self.position * current_price
            self.equity_curve.append({
                'datetime': current_time,
                'cash': self.cash,
                'position_value': self.position * current_price,
                'total_value': total_value,
                'position': self.position,
                'avg_cost': self.avg_cost,
                'price': current_price
            })
            
            # 检查卖出条件（止盈）
            if self.position > 0:
                profit_pct = (current_price - self.avg_cost) / self.avg_cost
                
                if profit_pct >= self.take_profit_pct:
                    # 止盈卖出
                    self._execute_sell(current_time, current_price, self.position, 
                                      reason='止盈', profit_pct=profit_pct)
            
            # 检查买入条件
            if prediction == 2 and prob_target > self.prob_threshold:
                # 情况1: 空仓，首次买入
                if self.position == 0:
                    self._execute_buy(current_time, current_price, 
                                     self.first_buy_amount, reason='首次买入')
                
                # 情况2: 持仓，检查是否可以加仓
                elif self.buy_times < self.max_buy_times:
                    # 检查是否浮盈
                    is_profit = current_price >= self.avg_cost
                    
                    # 浮盈时不买入（DCA策略）
                    if is_profit and not self.allow_profit_buy:
                        continue
                    
                    # 浮亏时，检查价格是否比上次买入价低
                    if not is_profit:
                        price_drop = (self.last_buy_price - current_price) / self.last_buy_price
                        if price_drop >= self.min_price_drop:
                            self._execute_buy(current_time, current_price,
                                            self.add_position_amount, reason='加仓')
        
        # 计算回测结果
        results = self._calculate_results(df)
        
        return results
    
    def _execute_buy(self, time, price: float, amount: float, reason: str = ''):
        """
        执行买入
        
        参数:
            time: 交易时间
            price: 买入价格
            amount: 买入金额
            reason: 买入原因
        """
        # 检查资金是否充足
        if self.cash < amount:
            return
        
        # 计算手续费
        fee = amount * self.fee_rate
        actual_amount = amount - fee
        
        # 计算买入数量
        quantity = actual_amount / price
        
        # 更新持仓成本
        if self.position == 0:
            self.avg_cost = price
        else:
            total_cost = self.position * self.avg_cost + actual_amount
            self.position += quantity
            self.avg_cost = total_cost / self.position
            self.position -= quantity  # 先减去，等下再加回来
        
        # 更新状态
        self.cash -= amount
        self.position += quantity
        self.buy_times += 1
        self.last_buy_price = price
        
        # 记录交易
        self.trades.append({
            'datetime': time,
            'type': 'BUY',
            'price': price,
            'quantity': quantity,
            'amount': amount,
            'fee': fee,
            'avg_cost': self.avg_cost,
            'buy_times': self.buy_times,
            'reason': reason,
            'cash': self.cash,
            'position': self.position
        })
        
        logger.debug(f"[买入] {time} | 价格: ${price:.2f} | 数量: {quantity:.4f} | "
                    f"金额: ${amount:.2f} | 成本: ${self.avg_cost:.2f} | "
                    f"次数: {self.buy_times} | 原因: {reason}")
    
    def _execute_sell(self, time, price: float, quantity: float, 
                     reason: str = '', profit_pct: float = 0):
        """
        执行卖出
        
        参数:
            time: 交易时间
            price: 卖出价格
            quantity: 卖出数量
            reason: 卖出原因
            profit_pct: 盈利百分比
        """
        if self.position == 0:
            return
        
        # 计算卖出金额
        amount = quantity * price
        fee = amount * self.fee_rate
        actual_amount = amount - fee
        
        # 计算盈亏
        cost = quantity * self.avg_cost
        profit = actual_amount - cost
        
        # 更新状态
        self.cash += actual_amount
        self.position -= quantity
        
        # 如果全部卖出，重置状态
        if self.position < 0.0001:  # 避免浮点精度问题
            self.position = 0
            self.avg_cost = 0
            self.buy_times = 0
            self.last_buy_price = 0
        
        # 记录交易
        self.trades.append({
            'datetime': time,
            'type': 'SELL',
            'price': price,
            'quantity': quantity,
            'amount': amount,
            'fee': fee,
            'profit': profit,
            'profit_pct': profit_pct,
            'reason': reason,
            'cash': self.cash,
            'position': self.position
        })
        
        logger.debug(f"[卖出] {time} | 价格: ${price:.2f} | 数量: {quantity:.4f} | "
                    f"盈亏: ${profit:.2f} ({profit_pct*100:.2f}%) | 原因: {reason}")
    
    def _calculate_results(self, df: pd.DataFrame) -> Dict:
        """计算回测结果"""
        # 最终清算（如果还有持仓）
        if self.position > 0:
            final_price = df.iloc[-1]['close']
            final_time = df.iloc[-1]['datetime']
            logger.info(f"\n回测结束，强制平仓...")
            self._execute_sell(final_time, final_price, self.position, 
                             reason='回测结束', 
                             profit_pct=(final_price - self.avg_cost) / self.avg_cost)
        
        # 计算最终资金
        final_capital = self.cash
        
        # 买入持有策略
        buy_hold_quantity = self.initial_capital / df.iloc[0]['close']
        buy_hold_final = buy_hold_quantity * df.iloc[-1]['close']
        
        # 统计交易
        buy_trades = [t for t in self.trades if t['type'] == 'BUY']
        sell_trades = [t for t in self.trades if t['type'] == 'SELL']
        
        # 计算胜率
        profitable_trades = [t for t in sell_trades if t.get('profit', 0) > 0]
        win_rate = len(profitable_trades) / len(sell_trades) * 100 if sell_trades else 0
        
        # 计算最大回撤
        equity_df = pd.DataFrame(self.equity_curve)
        running_max = equity_df['total_value'].expanding().max()
        drawdown = (equity_df['total_value'] - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # 计算夏普比率
        equity_df['returns'] = equity_df['total_value'].pct_change()
        sharpe_ratio = equity_df['returns'].mean() / equity_df['returns'].std() * np.sqrt(252) if equity_df['returns'].std() > 0 else 0
        
        results = {
            'initial_capital': self.initial_capital,
            'final_capital': final_capital,
            'total_return': (final_capital / self.initial_capital - 1) * 100,
            'buy_hold_return': (buy_hold_final / self.initial_capital - 1) * 100,
            'excess_return': (final_capital / self.initial_capital - buy_hold_final / self.initial_capital) * 100,
            'total_trades': len(sell_trades),
            'total_buys': len(buy_trades),
            'win_rate': win_rate,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'trades': self.trades,
            'equity_curve': equity_df,
            'total_profit': sum(t.get('profit', 0) for t in sell_trades),
            'total_fees': sum(t.get('fee', 0) for t in self.trades),
        }
        
        self._print_results(results)
        
        return results
    
    def _print_results(self, results: Dict):
        """打印回测结果"""
        logger.info("\n" + "=" * 60)
        logger.info("回测结果")
        logger.info("=" * 60)
        logger.info(f"初始资金:        ${results['initial_capital']:,.2f}")
        logger.info(f"最终资金:        ${results['final_capital']:,.2f}")
        logger.info(f"策略收益率:      {results['total_return']:,.2f}%")
        logger.info(f"买入持有收益率:  {results['buy_hold_return']:,.2f}%")
        logger.info(f"超额收益:        {results['excess_return']:,.2f}%")
        logger.info(f"总交易次数:      {results['total_trades']}")
        logger.info(f"总买入次数:      {results['total_buys']}")
        logger.info(f"胜率:            {results['win_rate']:.2f}%")
        logger.info(f"最大回撤:        {results['max_drawdown']:.2f}%")
        logger.info(f"夏普比率:        {results['sharpe_ratio']:.4f}")
        logger.info(f"总盈亏:          ${results['total_profit']:,.2f}")
        logger.info(f"总手续费:        ${results['total_fees']:,.2f}")
        logger.info("=" * 60 + "\n")
    
    def plot_results(self, results: Dict, save_path: str = None):
        """绘制回测结果"""
        equity_df = results['equity_curve']
        trades = results['trades']
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # 1. Price and Trading Signals
        ax1 = axes[0]
        ax1.plot(equity_df['datetime'], equity_df['price'], label='Price', alpha=0.7, linewidth=1)
        
        buy_trades = [t for t in trades if t['type'] == 'BUY']
        sell_trades = [t for t in trades if t['type'] == 'SELL']
        
        if buy_trades:
            buy_times = [t['datetime'] for t in buy_trades]
            buy_prices = [t['price'] for t in buy_trades]
            ax1.scatter(buy_times, buy_prices, color='green', marker='^', 
                       s=100, label='Buy', alpha=0.7, zorder=5)
        
        if sell_trades:
            sell_times = [t['datetime'] for t in sell_trades]
            sell_prices = [t['price'] for t in sell_trades]
            ax1.scatter(sell_times, sell_prices, color='red', marker='v', 
                       s=100, label='Sell', alpha=0.7, zorder=5)
        
        ax1.set_title('Price and Trading Signals', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Equity Curve
        ax2 = axes[1]
        ax2.plot(equity_df['datetime'], equity_df['total_value'], 
                label=f"Total Assets ({results['total_return']:.2f}%)", 
                linewidth=2, color='blue')
        ax2.axhline(y=self.initial_capital, color='gray', linestyle='--', 
                   label='Initial Capital', alpha=0.5)
        ax2.set_title('Equity Curve', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Asset Value')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Drawdown
        ax3 = axes[2]
        running_max = equity_df['total_value'].expanding().max()
        drawdown = (equity_df['total_value'] - running_max) / running_max * 100
        ax3.fill_between(equity_df['datetime'], drawdown, 0, alpha=0.3, color='red')
        ax3.set_title(f'Drawdown (Max: {results["max_drawdown"]:.2f}%)', 
                     fontsize=14, fontweight='bold')
        ax3.set_ylabel('Drawdown (%)')
        ax3.set_xlabel('Time')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            logger.info(f"回测图表已保存: {save_path}")
        
        plt.close()
    
    def save_trades(self, filepath: str):
        """保存交易记录"""
        if not self.trades:
            logger.warning("没有交易记录")
            return
        
        trades_df = pd.DataFrame(self.trades)
        trades_df.to_csv(filepath, index=False)
        logger.info(f"交易记录已保存: {filepath}")
