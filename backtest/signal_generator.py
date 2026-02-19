# backtest/signal_generator.py
import pandas as pd
import numpy as np


class SignalGenerator:
    def __init__(self, buy_threshold=0.005, sell_threshold=-0.003):
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

    def generate(self, predictions_df):
        df = predictions_df.copy()
        df['signal'] = 0
        df.loc[df['predicted_return'] > self.buy_threshold, 'signal'] = 1
        df.loc[df['predicted_return'] < self.sell_threshold, 'signal'] = -1

        result = df[['date', 'stock_code', 'signal']].copy()
        if 'predicted_return' in df.columns:
            result['predicted_return'] = df['predicted_return'].values
        return result
