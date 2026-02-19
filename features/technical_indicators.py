import numpy as np
import pandas as pd

try:
    import talib
    TA_LIB_AVAILABLE = True
except ImportError:
    TA_LIB_AVAILABLE = False


class TechnicalIndicators:
    def __init__(self):
        self.ta_lib_available = TA_LIB_AVAILABLE

    def calculate_ma(self, df, windows=None, copy=True):
        if windows is None:
            windows = [5, 10, 20]
        if copy:
            df = df.copy()
        for window in windows:
            df[f'MA{window}'] = df['close'].rolling(window=window).mean()
        return df

    def calculate_ema(self, df, windows=None, copy=True):
        if windows is None:
            windows = [12, 26]
        if copy:
            df = df.copy()
        for window in windows:
            df[f'EMA{window}'] = df['close'].ewm(span=window, adjust=False).mean()
        return df

    def calculate_rsi(self, df, period=14, copy=True):
        if copy:
            df = df.copy()
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, np.inf)
        df['RSI'] = 100 - (100 / (1 + rs))
        df['RSI'] = df['RSI'].replace([np.inf, -np.inf], 50)
        return df

    def calculate_macd(self, df, fast=12, slow=26, signal=9, copy=True):
        if copy:
            df = df.copy()
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_hist'] = df['MACD'] - df['MACD_signal']
        return df

    def calculate_bollinger_bands(self, df, window=20, num_std=2.0, copy=True):
        if copy:
            df = df.copy()
        df['BB_middle'] = df['close'].rolling(window=window).mean()
        rolling_std = df['close'].rolling(window=window).std()
        df['BB_upper'] = df['BB_middle'] + (rolling_std * num_std)
        df['BB_lower'] = df['BB_middle'] - (rolling_std * num_std)
        return df

    def calculate_atr(self, df, period=14, copy=True):
        if copy:
            df = df.copy()
        prev_close = df['close'].shift().fillna(df['close'])
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - prev_close)
        low_close = np.abs(df['low'] - prev_close)
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = true_range.rolling(window=period).mean()
        return df

    def calculate_volume_indicators(self, df, windows=None, copy=True):
        if windows is None:
            windows = [5, 10, 20]
        if copy:
            df = df.copy()
        for window in windows:
            df[f'Volume_MA{window}'] = df['volume'].rolling(window=window).mean()
        return df

    def calculate_kdj(self, df, n=9, m1=3, m2=3, copy=True):
        """KDJ stochastic oscillator."""
        if copy:
            df = df.copy()
        low_n = df['low'].rolling(window=n).min()
        high_n = df['high'].rolling(window=n).max()
        rsv = (df['close'] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
        rsv = rsv.fillna(50)
        df['K'] = rsv.ewm(com=m1 - 1, adjust=False).mean()
        df['D'] = df['K'].ewm(com=m2 - 1, adjust=False).mean()
        df['J'] = 3 * df['K'] - 2 * df['D']
        return df

    def calculate_williams_r(self, df, period=14, copy=True):
        if copy:
            df = df.copy()
        high_n = df['high'].rolling(window=period).max()
        low_n = df['low'].rolling(window=period).min()
        denom = (high_n - low_n).replace(0, np.nan)
        df['WR'] = (high_n - df['close']) / denom * -100
        return df

    def calculate_obv(self, df, copy=True):
        """On-Balance Volume."""
        if copy:
            df = df.copy()
        sign = np.sign(df['close'].diff())
        sign.iloc[0] = 0
        df['OBV'] = (sign * df['volume']).cumsum()
        return df

    def calculate_momentum(self, df, periods=None, copy=True):
        if periods is None:
            periods = [5, 10, 20]
        if copy:
            df = df.copy()
        for p in periods:
            df[f'MOM{p}'] = df['close'].pct_change(p)
        return df

    def calculate_all(self, df):
        df = df.copy()

        df = self.calculate_ma(df, windows=[5, 10, 20], copy=False)
        df = self.calculate_ema(df, windows=[12, 26], copy=False)
        df = self.calculate_rsi(df, period=14, copy=False)
        df = self.calculate_macd(df, copy=False)
        df = self.calculate_bollinger_bands(df, window=20, num_std=2.0, copy=False)
        df = self.calculate_atr(df, period=14, copy=False)
        df = self.calculate_volume_indicators(df, windows=[5, 10], copy=False)
        df = self.calculate_kdj(df, copy=False)
        df = self.calculate_williams_r(df, copy=False)
        df = self.calculate_obv(df, copy=False)
        df = self.calculate_momentum(df, periods=[5, 10, 20], copy=False)

        if 'BB_upper' in df.columns and 'BB_lower' in df.columns and 'BB_middle' in df.columns:
            denom = df['BB_middle'].replace(0, np.nan)
            df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / denom
            df['BB_width'] = df['BB_width'].fillna(0)

            df['BB_pct'] = (df['close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower']).replace(0, np.nan)
            df['BB_pct'] = df['BB_pct'].fillna(0.5)

        if 'ATR' in df.columns:
            df['ATR_pct'] = df['ATR'] / df['close'].replace(0, np.nan)

        return df
