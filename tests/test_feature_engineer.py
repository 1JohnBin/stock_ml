# tests/test_feature_engineer.py
import pandas as pd
import numpy as np
from features.feature_engineer import FeatureEngineer


def test_feature_engineer():
    # 创建测试数据
    dates = pd.date_range('2024-01-01', periods=100)
    df = pd.DataFrame({
        'date': dates,
        'stock_code': '000001',
        'open': np.random.rand(100) * 100,
        'high': np.random.rand(100) * 100,
        'low': np.random.rand(100) * 100,
        'close': np.random.rand(100) * 100,
        'volume': np.random.rand(100) * 1000000,
        'amount': np.random.rand(100) * 100000000
    })
    
    engineer = FeatureEngineer()
    features, target = engineer.create_features(df)
    
    assert isinstance(features, pd.DataFrame)
    assert isinstance(target, pd.Series)
    assert len(features) == len(target)
    assert 'MA5_lag1' in features.columns
