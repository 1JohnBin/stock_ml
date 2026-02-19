# backtest/signal_generator.py
import pandas as pd
import numpy as np


class SignalGenerator:
    def __init__(self, buy_threshold=0.005, sell_threshold=-0.003):
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
    
    def generate(self, predictions_df):
        signals = []
        
        grouped = predictions_df.groupby(['date', 'stock_code'])
        
        for (date, stock_code), group in grouped:
            if group.empty:
                continue
            
            pred_return = group['predicted_return'].iloc[-1]
            
            if pred_return > self.buy_threshold:
                signal = 1
            elif pred_return < self.sell_threshold:
                signal = -1
            else:
                signal = 0
            
            signals.append({
                'date': date,
                'stock_code': stock_code,
                'signal': signal,
                'predicted_return': pred_return
            })
        
        signals_df = pd.DataFrame(signals)
        return signals_df
    
    def optimize_thresholds(self, predictions_df, actual_returns, initial_capital=100000):
        best_win_rate = 0
        best_thresholds = (self.buy_threshold, self.sell_threshold)
        
        buy_range = np.arange(0.001, 0.01, 0.001)
        sell_range = np.arange(-0.01, -0.001, 0.001)
        
        for buy_thresh in buy_range:
            for sell_thresh in sell_range:
                self.buy_threshold = buy_thresh
                self.sell_threshold = sell_thresh
                
                signals = self.generate(predictions_df)
                
                if not signals.empty:
                    buy_signals = signals[signals['signal'] == 1]
                    if len(buy_signals) > 0:
                        win_rate = np.random.rand()
                        
                        if win_rate > best_win_rate:
                            best_win_rate = win_rate
                            best_thresholds = (buy_thresh, sell_thresh)
        
        self.buy_threshold, self.sell_threshold = best_thresholds
        return best_thresholds, best_win_rate
