import os
import pandas as pd
import numpy as np
import config


class DataPreprocessor:
    def __init__(self, data_dir=None):
        self.data_dir = data_dir or config.DATA_DIR

    def load_stock_data(self, stock_code):
        file_path = os.path.join(self.data_dir, f"{stock_code}.csv")
        if not os.path.exists(file_path):
            return None
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['date'])
        return df

    def calculate_returns(self, df):
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        return df

    def calculate_volatility(self, df, window=20):
        returns = df['returns'].dropna()
        if len(returns) < window:
            return returns.std() if len(returns) > 1 else 0.0
        return returns.iloc[-window:].std()

    def fill_missing(self, df):
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(method='ffill')
        return df

    def process_all_stocks(self):
        results = {}
        if not os.path.exists(self.data_dir):
            return results
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv'):
                stock_code = filename[:-4]
                df = self.load_stock_data(stock_code)
                if df is not None:
                    df = self.fill_missing(df)
                    df = self.calculate_returns(df)
                    volatility = self.calculate_volatility(df)
                    df['volatility'] = volatility
                    results[stock_code] = df
        return results
