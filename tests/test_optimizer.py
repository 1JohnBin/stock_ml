# tests/test_optimizer.py
import pandas as pd
import numpy as np
from optimization.optimizer import StrategyOptimizer

def test_strategy_optimizer():
    # 创建测试数据
    dates = pd.date_range('2024-01-01', periods=100)
    features = pd.DataFrame(np.random.randn(100, 10))
    target = pd.Series(np.random.randn(100))
    
    optimizer = StrategyOptimizer()
    
    # 测试参数优化
    best_params, best_score = optimizer.optimize_parameters(features, target)
    
    assert 'buy_threshold' in best_params
    assert 'sell_threshold' in best_params
    assert best_score >= 0
