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

    def calculate_ma(self, df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
        if windows is None:
            windows = [5, 10, 20]
        
        df = df.copy()
        
        for window in windows:
            col_name = f'MA{window}'
            if self.ta_lib_available:
                df[col_name] = talib.MA(df['close'].values, timeperiod=window)
            else:
                df[col_name] = df['close'].rolling(window=window).mean()
        
        return df

    def calculate_ema(self, df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
        if windows is None:
            windows = [12, 26]
        
        df = df.copy()
        
        for window in windows:
            col_name = f'EMA{window}'
            if self.ta_lib_available:
                df[col_name] = talib.EMA(df['close'].values, timeperiod=window)
            else:
                df[col_name] = df['close'].ewm(span=window, adjust=False).mean()
        
        return df

    def calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        df = df.copy()
        
        if self.ta_lib_available:
            df['RSI'] = talib.RSI(df['close'].values, timeperiod=period)
        else:
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
        
        return df

    def calculate_macd(self, df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        df = df.copy()
        
        if self.ta_lib_available:
            df['MACD'], df['MACD_signal'], df['MACD_hist'] = talib.MACD(
                df['close'].values,
                fastperiod=fast,
                slowperiod=slow,
                signalperiod=signal
            )
        else:
            ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
            ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
            df['MACD'] = ema_fast - ema_slow
            df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
            df['MACD_hist'] = df['MACD'] - df['MACD_signal']
        
        return df

    def calculate_bollinger_bands(self, df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        df = df.copy()
        
        if self.ta_lib_available:
            df['BB_upper'], df['BB_middle'], df['BB_lower'] = talib.BBANDS(
                df['close'].values,
                timeperiod=window,
                nbdevup=num_std,
                nbdevdn=num_std
            )
        else:
            df['BB_middle'] = df['close'].rolling(window=window).mean()
            rolling_std = df['close'].rolling(window=window).std()
            df['BB_upper'] = df['BB_middle'] + (rolling_std * num_std)
            df['BB_lower'] = df['BB_middle'] - (rolling_std * num_std)
        
        return df

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        df = df.copy()
        
        if self.ta_lib_available:
            df['ATR'] = talib.ATR(
                df['high'].values,
                df['low'].values,
                df['close'].values,
                timeperiod=period
            )
        else:
            high_low = df['high'] - df['low']
            high_close = np.abs(df['high'] - df['close'].shift())
            low_close = np.abs(df['low'] - df['close'].shift())
            
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            df['ATR'] = true_range.rolling(window=period).mean()
        
        return df

    def calculate_volume_indicators(self, df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
        if windows is None:
            windows = [5, 10, 20]
        
        df = df.copy()
        
        for window in windows:
            col_name = f'Volume_MA{window}'
            df[col_name] = df['volume'].rolling(window=window).mean()
        
        return df

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df = self.calculate_ma(df, windows=[5, 10])
        df = self.calculate_ema(df, windows=[12, 26])
        df = self.calculate_rsi(df, period=14)
        df = self.calculate_macd(df)
        df = self.calculate_bollinger_bands(df, window=20, num_std=2.0)
        df = self.calculate_atr(df, period=14)
        df = self.calculate_volume_indicators(df, windows=[5, 10])
        
        if 'BB_upper' in df.columns and 'BB_lower' in df.columns and 'BB_middle' in df.columns:
            df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
        
        return df
