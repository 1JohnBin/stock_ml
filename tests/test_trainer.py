# tests/test_trainer.py
import pandas as pd
import numpy as np
from models.trainer import ModelTrainer


def test_model_trainer():
    # 创建测试数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X = pd.DataFrame(np.random.randn(n_samples, n_features))
    y = pd.Series(np.random.randn(n_samples))
    
    trainer = ModelTrainer()
    model, metrics = trainer.train(X, y)
    
    assert model is not None
    assert 'val_rmse' in metrics
    assert 'val_mae' in metrics
    assert 'val_r2' in metrics
