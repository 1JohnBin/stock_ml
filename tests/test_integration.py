# tests/test_integration.py
import pytest
import pandas as pd
import numpy as np
import os
from data.downloader import StockDownloader
from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from models.trainer import ModelTrainer

def test_integration_pipeline():
    """测试完整流水线（使用模拟数据）"""
    # 创建模拟数据
    np.random.seed(42)
    n_stocks = 5
    n_days = 100
    
    all_data = []
    for i in range(n_stocks):
        dates = pd.date_range('2024-01-01', periods=n_days)
        stock_code = f'00000{i+1}'
        
        df = pd.DataFrame({
            'date': dates,
            'stock_code': stock_code,
            'open': 100 + np.random.randn(n_days).cumsum(),
            'high': 100 + np.random.randn(n_days).cumsum() + 1,
            'low': 100 + np.random.randn(n_days).cumsum() - 1,
            'close': 100 + np.random.randn(n_days).cumsum(),
            'volume': np.random.rand(n_days) * 1000000,
            'amount': np.random.rand(n_days) * 100000000
        })
        
        all_data.append(df)
    
    combined_data = pd.concat(all_data, ignore_index=True)
    
    # 1. 预处理
    preprocessor = DataPreprocessor()
    # 跳过实际文件加载，直接使用模拟数据
    
    # 2. 特征工程
    engineer = FeatureEngineer(target_period=3)
    features, target = engineer.create_dataset(combined_data)
    
    assert not features.empty
    assert not target.empty
    assert len(features) == len(target)
    
    # 3. 模型训练
    trainer = ModelTrainer()
    # 移除stock_code列（非数值特征）
    features_for_model = features.drop(columns=['stock_code'], errors='ignore')
    # 移除NaN值（特征工程产生的前几行和最后几行）
    valid_idx = ~(features_for_model.isna().any(axis=1) | target.isna())
    features_clean = features_for_model[valid_idx]
    target_clean = target[valid_idx]
    model, metrics = trainer.train(features_clean, target_clean, optimize=False)
    
    assert model is not None
    assert 'train_rmse' in metrics
    assert 'val_rmse' in metrics
    
    print("集成测试通过！")
