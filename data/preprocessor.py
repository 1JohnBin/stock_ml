import os
import pandas as pd
import numpy as np
import config


COLUMN_RENAME_MAP = {
    '日期': 'date', '股票代码': 'code',
    '开盘': 'open', '收盘': 'close', '最高': 'high', '最低': 'low',
    '成交量': 'volume', '成交额': 'amount', '换手率': 'turn',
    '涨跌幅': 'pctChg', '涨跌额': 'pctChange', '振幅': 'amplitude',
}


class DataPreprocessor:
    def __init__(self, data_dir=None):
        self.data_dir = data_dir or config.DATA_DIR

    def load_stock_data(self, stock_code):
        file_path = os.path.join(self.data_dir, f"{stock_code}.csv")
        if not os.path.exists(file_path):
            return None
        df = pd.read_csv(file_path)

        rename = {k: v for k, v in COLUMN_RENAME_MAP.items() if k in df.columns}
        if rename:
            df = df.rename(columns=rename)

        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
        return df

    def calculate_returns(self, df):
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        df['return_1d'] = df['close'].pct_change(1)
        df['return_3d'] = df['close'].pct_change(3)
        df['return_5d'] = df['close'].pct_change(5)
        return df

    def calculate_volatility(self, df, window=20):
        df = df.copy()
        df['volatility'] = df['returns'].rolling(window=window).std()
        return df

    def calculate_volume_ratio(self, df, window=5):
        df = df.copy()
        vol_ma = df['volume'].rolling(window=window).mean()
        df['volume_ratio'] = df['volume'] / vol_ma.replace(0, np.nan)
        return df

    def fill_missing(self, df):
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].ffill()
        return df

    def process_single_stock(self, stock_code):
        df = self.load_stock_data(stock_code)
        if df is None or df.empty:
            return None
        if 'close' not in df.columns or 'volume' not in df.columns:
            return None

        df = self.fill_missing(df)
        df = self.calculate_returns(df)
        df = self.calculate_volatility(df)
        df = self.calculate_volume_ratio(df)
        df['stock_code'] = stock_code
        return df

    def process_all_stocks(self, max_stocks=None):
        if not os.path.exists(self.data_dir):
            return pd.DataFrame()

        stock_files = [
            f[:-4] for f in sorted(os.listdir(self.data_dir))
            if f.endswith('.csv')
            and not f.startswith('stock_list')
            and not f.startswith('index_')
            and not f.startswith('processed_')
        ]

        if max_stocks:
            stock_files = stock_files[:max_stocks]

        frames = []
        for stock_code in stock_files:
            df = self.process_single_stock(stock_code)
            if df is not None and len(df) >= 50:
                frames.append(df)

        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, ignore_index=True)
        print(f"  已加载 {len(frames)} 只股票, 共 {len(result)} 行")
        return result
