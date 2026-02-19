import pandas as pd
import numpy as np
from features.technical_indicators import TechnicalIndicators


class FeatureEngineer:
    def __init__(self, target_period=3):
        self.target_period = target_period
        self.technical = TechnicalIndicators()

    def create_features(self, df):
        df = self.technical.calculate_all(df)

        feature_cols = [
            'MA5', 'MA10', 'MA20', 'EMA12', 'EMA26',
            'RSI', 'MACD', 'MACD_signal', 'MACD_hist',
            'BB_width', 'BB_pct', 'ATR', 'ATR_pct',
            'volume_ratio', 'return_1d', 'return_3d', 'return_5d', 'volatility',
            'K', 'D', 'J', 'WR',
            'MOM5', 'MOM10', 'MOM20',
        ]

        available_cols = [col for col in feature_cols if col in df.columns]

        features = pd.DataFrame(index=df.index)

        for col in available_cols:
            features[f'{col}_current'] = df[col].values

        for lag in range(1, 4):
            for col in available_cols:
                features[f'{col}_lag{lag}'] = df[col].shift(lag).values

        # Price-relative features
        if 'close' in df.columns:
            for ma_col in ['MA5', 'MA10', 'MA20']:
                if ma_col in df.columns:
                    denom = df[ma_col].replace(0, np.nan)
                    features[f'close_over_{ma_col}'] = (df['close'] / denom).values

        # Intraday range
        if all(c in df.columns for c in ['high', 'low', 'close']):
            features['intraday_range'] = ((df['high'] - df['low']) / df['close'].replace(0, np.nan)).values

        # Volume change
        if 'volume' in df.columns:
            features['volume_change'] = df['volume'].pct_change().values
            features['volume_change_lag1'] = df['volume'].pct_change().shift(1).values

        # OBV trend (normalized)
        if 'OBV' in df.columns:
            obv_ma5 = df['OBV'].rolling(5).mean()
            features['OBV_trend'] = (df['OBV'] / obv_ma5.replace(0, np.nan)).values

        # Target: future N-day return
        target = df['close'].pct_change(self.target_period).shift(-self.target_period)
        target.name = f'target_return_{self.target_period}d'

        if 'date' in df.columns:
            features['date'] = df['date'].values

        valid = features.notna().all(axis=1) & target.notna()
        features = features.loc[valid].reset_index(drop=True)
        target = target.loc[valid].reset_index(drop=True)

        return features, target

    def create_dataset(self, df_all):
        all_features = []
        all_targets = []

        stocks = df_all['stock_code'].unique()

        for stock in stocks:
            stock_df = df_all[df_all['stock_code'] == stock].copy()
            if len(stock_df) < 60:
                continue

            features, target = self.create_features(stock_df)
            if features.empty:
                continue

            features['stock_code'] = stock
            all_features.append(features)
            all_targets.append(target)

        if not all_features:
            return pd.DataFrame(), pd.Series(dtype=float)

        features_combined = pd.concat(all_features, ignore_index=True)
        target_combined = pd.concat(all_targets, ignore_index=True)

        return features_combined, target_combined
