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
            'BB_width', 'ATR', 'volume_ratio',
            'return_1d', 'return_3d', 'return_5d', 'volatility'
        ]
        
        available_cols = [col for col in feature_cols if col in df.columns]
        
        features = pd.DataFrame()
        for lag in range(1, 6):
            for col in available_cols:
                features[f'{col}_lag{lag}'] = df[col].shift(lag)
        
        for col in available_cols:
            features[f'{col}_current'] = df[col]
        
        target = df['close'].pct_change(self.target_period).shift(-self.target_period)
        target.name = f'target_return_{self.target_period}d'
        
        aligned_idx = features.index.intersection(target.index)
        features = features.loc[aligned_idx]
        target = target.loc[aligned_idx]
        
        return features, target
    
    def create_dataset(self, df_all):
        all_features = []
        all_targets = []
        
        stocks = df_all['stock_code'].unique()
        
        for stock in stocks:
            stock_df = df_all[df_all['stock_code'] == stock].copy()
            if len(stock_df) < 50:
                continue
            
            features, target = self.create_features(stock_df)
            if features.empty:
                continue
            
            features['stock_code'] = stock
            
            all_features.append(features)
            all_targets.append(target)
        
        features_combined = pd.concat(all_features, ignore_index=True)
        target_combined = pd.concat(all_targets, ignore_index=True)
        
        return features_combined, target_combined
