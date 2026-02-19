# backtest/engine.py
import pandas as pd
import numpy as np
from config import INITIAL_CAPITAL, COMMISSION_RATE, MIN_COMMISSION, STAMP_TAX_RATE, SLIPPAGE

class BacktestEngine:
    def __init__(self, initial_capital=INITIAL_CAPITAL, commission_rate=COMMISSION_RATE,
                 min_commission=MIN_COMMISSION, stamp_tax_rate=STAMP_TAX_RATE,
                 slippage=SLIPPAGE, max_positions=5):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage = slippage
        self.max_positions = max_positions
        
        self.reset()
    
    def reset(self):
        """重置回测状态"""
        self.capital = self.initial_capital
        self.positions = {}  # {stock_code: {'shares': int, 'entry_price': float, 'entry_date': date}}
        self.trades = []
        self.portfolio_values = []
        self.dates = []
    
    def calculate_commission(self, amount):
        """计算交易佣金"""
        commission = amount * self.commission_rate
        return max(commission, self.min_commission)
    
    def execute_trade(self, date, stock_code, signal, price, shares=None):
        """执行交易"""
        trade_price = price * (1 + self.slippage if signal > 0 else 1 - self.slippage)
        
        if signal > 0:  # 买入
            if shares is None:
                # 计算可买入股数（每只股票平均分配资金）
                available_per_stock = self.capital / self.max_positions
                shares = int(available_per_stock // trade_price)
            
            if shares <= 0:
                return False
            
            cost = trade_price * shares
            commission = self.calculate_commission(cost)
            total_cost = cost + commission
            
            if total_cost > self.capital:
                # 调整股数
                shares = int((self.capital - commission) // trade_price)
                if shares <= 0:
                    return False
                cost = trade_price * shares
                commission = self.calculate_commission(cost)
                total_cost = cost + commission
            
            # 更新状态
            self.capital -= total_cost
            self.positions[stock_code] = {
                'shares': shares,
                'entry_price': trade_price,
                'entry_date': date,
                'stop_loss': trade_price * 0.98,  # 止损-2%
                'take_profit': trade_price * 1.03  # 止盈+3%
            }
            
            self.trades.append({
                'date': date,
                'stock_code': stock_code,
                'action': 'buy',
                'price': trade_price,
                'shares': shares,
                'commission': commission,
                'total_cost': total_cost
            })
            
            return True
        
        elif signal < 0:  # 卖出
            if stock_code not in self.positions:
                return False
            
            position = self.positions[stock_code]
            shares = position['shares']
            revenue = trade_price * shares
            commission = self.calculate_commission(revenue)
            stamp_tax = revenue * self.stamp_tax_rate
            net_revenue = revenue - commission - stamp_tax
            
            # 计算盈亏
            pnl = (trade_price - position['entry_price']) * shares - commission - stamp_tax
            
            # 更新状态
            self.capital += net_revenue
            del self.positions[stock_code]
            
            self.trades.append({
                'date': date,
                'stock_code': stock_code,
                'action': 'sell',
                'price': trade_price,
                'shares': shares,
                'commission': commission,
                'stamp_tax': stamp_tax,
                'pnl': pnl,
                'net_revenue': net_revenue
            })
            
            return True
        
        return False
    
    def check_stop_loss_take_profit(self, date, stock_code, price):
        """检查止损止盈"""
        if stock_code not in self.positions:
            return False
        
        position = self.positions[stock_code]
        
        # 检查止损
        if price <= position['stop_loss']:
            self.execute_trade(date, stock_code, -1, price)
            return True
        
        # 检查止盈
        if price >= position['take_profit']:
            self.execute_trade(date, stock_code, -1, price)
            return True
        
        # 检查持有时间超过3天
        if (date - position['entry_date']).days >= 3:
            self.execute_trade(date, stock_code, -1, price)
            return True
        
        return False
    
    def run(self, prices_df, signals_df):
        """运行回测"""
        self.reset()
        
        # 按日期排序
        dates = sorted(prices_df['date'].unique())
        
        for date in dates:
            self.dates.append(date)
            
            # 获取当日价格数据
            daily_prices = prices_df[prices_df['date'] == date].set_index('stock_code')
            
            # 获取当日信号
            daily_signals = signals_df[signals_df['date'] == date].set_index('stock_code')
            
            # 先检查现有持仓的止损止盈
            for stock_code in list(self.positions.keys()):
                if stock_code in daily_prices.index:
                    price = daily_prices.loc[stock_code, 'close']
                    self.check_stop_loss_take_profit(date, stock_code, price)
            
            # 执行新信号
            for stock_code, row in daily_signals.iterrows():
                if stock_code in daily_prices.index:
                    signal = row['signal']
                    price = daily_prices.loc[stock_code, 'close']
                    
                    if signal > 0 and len(self.positions) < self.max_positions:
                        self.execute_trade(date, stock_code, signal, price)
                    elif signal < 0 and stock_code in self.positions:
                        self.execute_trade(date, stock_code, signal, price)
            
            # 计算当日投资组合价值
            portfolio_value = self.capital
            for stock_code, position in self.positions.items():
                if stock_code in daily_prices.index:
                    price = daily_prices.loc[stock_code, 'close']
                    portfolio_value += price * position['shares']
            
            self.portfolio_values.append(portfolio_value)
        
        # 生成回测结果
        results = pd.DataFrame({
            'date': self.dates,
            'portfolio_value': self.portfolio_values
        })
        
        results['returns'] = results['portfolio_value'].pct_change()
        results['cumulative_returns'] = (1 + results['returns']).cumprod() - 1
        
        # 计算交易统计
        trades_df = pd.DataFrame(self.trades)
        
        return results, trades_df
    
    def calculate_metrics(self, results, trades_df):
        """计算回测指标"""
        if trades_df.empty:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'avg_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0
            }
        
        # 胜率
        profitable_trades = trades_df[trades_df['action'] == 'sell']['pnl'] > 0
        win_rate = profitable_trades.mean() if len(profitable_trades) > 0 else 0
        
        # 夏普比率（假设无风险利率为0）
        returns = results['returns'].dropna()
        if returns.std() > 0:
            sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # 最大回撤
        cumulative = results['portfolio_value']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # 年化收益率
        total_days = (results['date'].max() - results['date'].min()).days
        if total_days > 0:
            total_return = results['portfolio_value'].iloc[-1] / results['portfolio_value'].iloc[0] - 1
            annual_return = (1 + total_return) ** (365 / total_days) - 1
        else:
            annual_return = 0
        
        metrics = {
            'total_trades': len(trades_df),
            'win_rate': win_rate,
            'avg_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'avg_holding_days': 0,  # 需要额外计算
            'profit_factor': 0      # 需要额外计算
        }
        
        return metrics
