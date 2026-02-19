# tests/test_signal_generator.py
import pandas as pd
import numpy as np
from backtest.signal_generator import SignalGenerator

def test_signal_generator():
    # 创建测试数据
    dates = pd.date_range('2024-01-01', periods=100)
    predictions = pd.DataFrame({
        'date': dates,
        'stock_code': '000001',
        'predicted_return': np.random.randn(100) * 0.01
    })
    
    generator = SignalGenerator(buy_threshold=0.005, sell_threshold=-0.003)
    signals = generator.generate(predictions)
    
    assert 'signal' in signals.columns
    assert signals['signal'].isin([-1, 0, 1]).all()
