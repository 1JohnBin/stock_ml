# tests/test_engine.py
import pandas as pd
import numpy as np
from backtest.engine import BacktestEngine

def test_backtest_engine():
    # 创建测试数据
    dates = pd.date_range('2024-01-01', periods=100)
    prices = pd.DataFrame({
        'date': dates,
        'stock_code': '000001',
        'open': 100 + np.random.randn(100).cumsum(),
        'close': 100 + np.random.randn(100).cumsum(),
        'high': 100 + np.random.randn(100).cumsum() + 1,
        'low': 100 + np.random.randn(100).cumsum() - 1,
        'volume': np.random.rand(100) * 1000000
    })
    
    # 创建模拟信号
    signals = pd.DataFrame({
        'date': dates,
        'stock_code': '000001',
        'signal': np.random.choice([-1, 0, 1], size=100)
    })
    
    engine = BacktestEngine(initial_capital=100000)
    results, trades_df = engine.run(prices, signals)
    
    assert 'portfolio_value' in results.columns
    assert 'returns' in results.columns
    assert 'cumulative_returns' in results.columns
