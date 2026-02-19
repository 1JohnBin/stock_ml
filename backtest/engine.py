# backtest/engine.py
import pandas as pd
import numpy as np
from config import INITIAL_CAPITAL, COMMISSION_RATE, MIN_COMMISSION, STAMP_TAX_RATE, SLIPPAGE


class BacktestEngine:
    def __init__(self, initial_capital=INITIAL_CAPITAL, commission_rate=COMMISSION_RATE,
                 min_commission=MIN_COMMISSION, stamp_tax_rate=STAMP_TAX_RATE,
                 slippage=SLIPPAGE, max_positions=5,
                 stop_loss_pct=0.03, take_profit_pct=0.05, max_hold_days=5,
                 top_n_per_day=3):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage = slippage
        self.max_positions = max_positions
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_hold_days = max_hold_days
        self.top_n_per_day = top_n_per_day

    def run(self, prices_df, signals_df):
        capital = self.initial_capital
        positions = {}  # {stock: {shares, entry_price, hold_days, highest}}
        trades = []
        portfolio_values = []
        date_list = []

        # Pre-index for O(1) lookups
        price_map = {}
        for _, row in prices_df.iterrows():
            d = row['date']
            sc = row['stock_code']
            price_map.setdefault(d, {})[sc] = row['close']

        signal_map = {}
        for _, row in signals_df.iterrows():
            d = row['date']
            sc = row['stock_code']
            sig = row['signal']
            pred = row.get('predicted_return', 0)
            signal_map.setdefault(d, []).append((sc, sig, pred))

        dates = sorted(price_map.keys())
        sl_pct = self.slippage
        comm_rate = self.commission_rate
        min_comm = self.min_commission
        stamp_rate = self.stamp_tax_rate

        for date in dates:
            day_prices = price_map[date]
            date_list.append(date)

            # 1) Check exits for existing positions
            for sc in list(positions.keys()):
                if sc not in day_prices:
                    continue
                pos = positions[sc]
                price = day_prices[sc]

                if price > pos['highest']:
                    pos['highest'] = price

                pnl_pct = (price - pos['entry_price']) / pos['entry_price']
                pos['hold_days'] += 1
                sell = False
                reason = ''

                if pnl_pct <= -self.stop_loss_pct:
                    sell, reason = True, 'stop_loss'
                elif pnl_pct >= self.take_profit_pct:
                    sell, reason = True, 'take_profit'
                elif pos['highest'] > pos['entry_price']:
                    drop = (price - pos['highest']) / pos['highest']
                    if drop <= -0.02 and pnl_pct > 0:
                        sell, reason = True, 'trailing'
                if not sell and pos['hold_days'] >= self.max_hold_days:
                    sell, reason = True, 'max_hold'

                if sell:
                    tp = price * (1 - sl_pct)
                    rev = tp * pos['shares']
                    comm = max(rev * comm_rate, min_comm)
                    tax = rev * stamp_rate
                    net = rev - comm - tax
                    pnl = net - (pos['entry_price'] * pos['shares'] + max(pos['entry_price'] * pos['shares'] * comm_rate, min_comm))
                    capital += net
                    trades.append({'date': date, 'stock_code': sc, 'action': 'sell',
                                   'price': tp, 'shares': pos['shares'], 'pnl': pnl, 'reason': reason})
                    del positions[sc]

            # 2) Sell signals
            day_sigs = signal_map.get(date, [])
            for (sc, sig, pred) in day_sigs:
                if sig < 0 and sc in positions and sc in day_prices:
                    pos = positions[sc]
                    price = day_prices[sc]
                    tp = price * (1 - sl_pct)
                    rev = tp * pos['shares']
                    comm = max(rev * comm_rate, min_comm)
                    tax = rev * stamp_rate
                    net = rev - comm - tax
                    pnl = net - (pos['entry_price'] * pos['shares'] + max(pos['entry_price'] * pos['shares'] * comm_rate, min_comm))
                    capital += net
                    trades.append({'date': date, 'stock_code': sc, 'action': 'sell',
                                   'price': tp, 'shares': pos['shares'], 'pnl': pnl, 'reason': 'signal'})
                    del positions[sc]

            # 3) Buy signals: top N by predicted return
            buys = sorted([(sc, sig, pred) for (sc, sig, pred) in day_sigs if sig > 0],
                          key=lambda x: -x[2])
            buys = buys[:self.top_n_per_day]

            port_value = capital
            for sc2, pos2 in positions.items():
                if sc2 in day_prices:
                    port_value += day_prices[sc2] * pos2['shares']

            for (sc, sig, pred) in buys:
                if len(positions) >= self.max_positions:
                    break
                if sc in positions or sc not in day_prices:
                    continue
                price = day_prices[sc]
                tp = price * (1 + sl_pct)
                alloc = min(capital * 0.95, port_value / self.max_positions)
                shares = int(alloc // tp // 100) * 100
                if shares <= 0:
                    continue
                cost = tp * shares
                comm = max(cost * comm_rate, min_comm)
                total = cost + comm
                if total > capital:
                    shares -= 100
                    if shares <= 0:
                        continue
                    cost = tp * shares
                    comm = max(cost * comm_rate, min_comm)
                    total = cost + comm
                capital -= total
                positions[sc] = {'shares': shares, 'entry_price': tp, 'hold_days': 0, 'highest': tp}
                trades.append({'date': date, 'stock_code': sc, 'action': 'buy',
                               'price': tp, 'shares': shares, 'commission': comm})

            # Portfolio value
            pv = capital
            for sc, pos in positions.items():
                if sc in day_prices:
                    pv += day_prices[sc] * pos['shares']
            portfolio_values.append(pv)

        results = pd.DataFrame({'date': date_list, 'portfolio_value': portfolio_values})
        results['returns'] = results['portfolio_value'].pct_change()
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
        return results, trades_df

    def calculate_metrics(self, results, trades_df):
        if trades_df.empty or results.empty:
            return {'total_trades': 0, 'win_rate': 0, 'avg_return': 0,
                    'sharpe_ratio': 0, 'max_drawdown': 0, 'profit_factor': 0,
                    'final_value': self.initial_capital}

        sells = trades_df[trades_df['action'] == 'sell']
        if sells.empty:
            win_rate, profit_factor, avg_pnl = 0, 0, 0
        else:
            win_rate = (sells['pnl'] > 0).mean()
            tp = sells.loc[sells['pnl'] > 0, 'pnl'].sum()
            tl = abs(sells.loc[sells['pnl'] <= 0, 'pnl'].sum())
            profit_factor = tp / tl if tl > 0 else float('inf')
            avg_pnl = sells['pnl'].mean()

        rets = results['returns'].dropna()
        sharpe = rets.mean() / rets.std() * np.sqrt(252) if len(rets) > 1 and rets.std() > 0 else 0

        cum = results['portfolio_value']
        peak = cum.expanding().max()
        dd = (cum - peak) / peak
        max_dd = dd.min()

        results_c = results.copy()
        results_c['date'] = pd.to_datetime(results_c['date'])
        days = (results_c['date'].max() - results_c['date'].min()).days
        if days > 0:
            total_ret = cum.iloc[-1] / cum.iloc[0] - 1
            annual = (1 + total_ret) ** (365 / days) - 1
        else:
            annual = 0

        return {
            'total_trades': len(sells), 'win_rate': win_rate,
            'avg_return': annual, 'sharpe_ratio': sharpe,
            'max_drawdown': max_dd, 'profit_factor': profit_factor,
            'avg_pnl': avg_pnl, 'final_value': cum.iloc[-1],
        }
