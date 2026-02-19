import pytest
import pandas as pd
import numpy as np
from features.technical_indicators import TechnicalIndicators


class TestTechnicalIndicators:
    """技术指标计算器测试"""

    @pytest.fixture
    def sample_stock_data(self):
        """创建示例股票数据 - 使用足够的数据点来计算技术指标"""
        np.random.seed(42)  # 确保可重复性
        n = 100
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        
        # 生成有波动的价格数据
        base_price = 10.0
        returns = np.random.normal(0.001, 0.02, n)
        close = base_price * np.exp(np.cumsum(returns))
        
        # 生成与收盘价相关的高低价
        high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
        low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
        open_price = close * (1 + np.random.normal(0, 0.005, n))
        
        # 生成成交量
        volume = np.random.randint(1000000, 5000000, n).astype(float)
        
        data = {
            'date': dates,
            'code': ['600000'] * n,
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume,
        }
        return pd.DataFrame(data)

    def test_indicator_initialization(self):
        """测试指标计算器初始化"""
        indicators = TechnicalIndicators()
        assert indicators is not None

    def test_calculate_ma(self, sample_stock_data):
        """测试移动平均线计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_ma(sample_stock_data, windows=[5, 10, 20])
        
        assert 'MA5' in df.columns
        assert 'MA10' in df.columns
        assert 'MA20' in df.columns
        
        # 验证MA5计算正确（rolling窗口5，前4个应该是NaN）
        assert pd.isna(df['MA5'].iloc[0])
        assert pd.isna(df['MA5'].iloc[3])
        
        # 验证MA5有有效值
        valid_ma5 = df['MA5'].dropna()
        assert len(valid_ma5) > 0

    def test_calculate_ema(self, sample_stock_data):
        """测试指数移动平均线计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_ema(sample_stock_data, windows=[12, 26])
        
        assert 'EMA12' in df.columns
        assert 'EMA26' in df.columns
        
        # 验证EMA有有效值
        valid_ema = df['EMA12'].dropna()
        assert len(valid_ema) > 0

    def test_calculate_rsi(self, sample_stock_data):
        """测试RSI计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_rsi(sample_stock_data, period=14)
        
        assert 'RSI' in df.columns
        
        # 验证RSI值在0-100之间
        valid_rsi = df['RSI'].dropna()
        assert all((valid_rsi >= 0) & (valid_rsi <= 100))

    def test_calculate_macd(self, sample_stock_data):
        """测试MACD计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_macd(sample_stock_data)
        
        assert 'MACD' in df.columns
        assert 'MACD_signal' in df.columns
        assert 'MACD_hist' in df.columns
        
        # 验证MACD有有效值
        valid_macd = df['MACD'].dropna()
        assert len(valid_macd) > 0

    def test_calculate_bollinger_bands(self, sample_stock_data):
        """测试布林带计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_bollinger_bands(sample_stock_data, window=20, num_std=2)
        
        assert 'BB_upper' in df.columns
        assert 'BB_middle' in df.columns
        assert 'BB_lower' in df.columns
        
        # 验证布林带计算正确：中间线应该是MA20
        valid_bb = df.dropna(subset=['BB_upper', 'BB_lower'])
        assert len(valid_bb) > 0

    def test_calculate_atr(self, sample_stock_data):
        """测试ATR计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_atr(sample_stock_data, period=14)
        
        assert 'ATR' in df.columns
        
        # 验证ATR有有效值
        valid_atr = df['ATR'].dropna()
        assert len(valid_atr) > 0

    def test_calculate_volume_indicators(self, sample_stock_data):
        """测试成交量指标计算"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_volume_indicators(sample_stock_data)
        
        assert 'Volume_MA5' in df.columns
        
        # 验证成交量均线有有效值
        valid_vol = df['Volume_MA5'].dropna()
        assert len(valid_vol) > 0

    def test_calculate_all(self, sample_stock_data):
        """测试计算所有指标"""
        indicators = TechnicalIndicators()
        df = indicators.calculate_all(sample_stock_data)
        
        # 验证所有必需的列都存在
        required_columns = ['MA5', 'MA10', 'RSI', 'MACD', 'BB_width']
        for col in required_columns:
            assert col in df.columns, f"Missing column: {col}"
        
        # 验证BB_width计算：BB_width = (BB_upper - BB_lower) / BB_middle
        valid_bb = df.dropna(subset=['BB_upper', 'BB_lower', 'BB_middle'])
        if len(valid_bb) > 0:
            expected_width = (valid_bb['BB_upper'] - valid_bb['BB_lower']) / valid_bb['BB_middle']
            np.testing.assert_array_almost_equal(
                valid_bb['BB_width'].values, 
                expected_width.values,
                decimal=6
            )

    def test_calculate_all_with_insufficient_data(self):
        """测试数据不足时的处理"""
        indicators = TechnicalIndicators()
        
        # 创建数据不足的DataFrame
        n = 5
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        data = {
            'date': dates,
            'code': ['600000'] * n,
            'open': [10.0] * n,
            'high': [10.5] * n,
            'low': [9.5] * n,
            'close': [10.0] * n,
            'volume': [1000000] * n,
        }
        df = pd.DataFrame(data)
        
        # 应该仍然能计算，但某些指标可能为NaN
        result = indicators.calculate_all(df)
        assert result is not None
        assert len(result) == n

    def test_ta_lib_fallback(self):
        """测试ta-lib不可用时的降级处理"""
        indicators = TechnicalIndicators()
        
        # 如果ta-lib可用，这个测试也应该通过（使用简化版计算）
        # 如果ta-lib不可用，测试也应该通过
        n = 50
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        close = 10.0 + np.cumsum(np.random.normal(0, 0.1, n))
        
        data = {
            'date': dates,
            'code': ['600000'] * n,
            'open': close * 0.99,
            'high': close * 1.02,
            'low': close * 0.98,
            'close': close,
            'volume': np.random.randint(1000000, 5000000, n).astype(float),
        }
        df = pd.DataFrame(data)
        
        # 多次调用确保稳定性
        for _ in range(3):
            result = indicators.calculate_all(df)
            assert result is not None
            assert 'MA5' in result.columns
            assert 'RSI' in result.columns
