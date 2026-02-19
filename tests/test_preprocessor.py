import os
import tempfile
import pytest
import pandas as pd
import numpy as np
from data.preprocessor import DataPreprocessor


class TestDataPreprocessor:
    def test_preprocessor_initialization(self):
        preprocessor = DataPreprocessor()
        assert preprocessor.data_dir is not None

    @pytest.fixture
    def temp_data_dir(self):
        """创建临时数据目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def sample_stock_data(self):
        """创建示例股票数据"""
        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        data = {
            'date': dates,
            'code': ['600000'] * 10,
            'open': [10.0, 10.2, 10.1, 10.3, 10.5, 10.4, 10.6, 10.8, 11.0, 10.9],
            'high': [10.5, 10.6, 10.5, 10.7, 10.9, 10.8, 11.0, 11.2, 11.4, 11.3],
            'low': [9.8, 10.0, 9.9, 10.1, 10.3, 10.2, 10.4, 10.6, 10.8, 10.7],
            'close': [10.2, 10.1, 10.3, 10.5, 10.4, 10.6, 10.8, 11.0, 10.9, 11.1],
            'volume': [1000000, 1100000, 900000, 1200000, 1300000, 950000, 1050000, 1150000, 1250000, 1350000],
            'amount': [10200000, 11100000, 9090000, 12600000, 13520000, 9880000, 11130000, 12650000, 13630000, 14985000],
            'turn': [1.2, 1.3, 1.1, 1.4, 1.5, 1.1, 1.2, 1.3, 1.4, 1.5],
            'pctChg': [2.0, -1.0, 2.0, 1.9, -1.0, 1.9, 1.9, 1.9, -0.9, 1.8]
        }
        return pd.DataFrame(data)

    @pytest.fixture
    def sample_stock_with_missing(self):
        """创建包含缺失值的数据"""
        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        data = {
            'date': dates,
            'code': ['600000'] * 10,
            'open': [10.0, np.nan, 10.1, 10.3, 10.5, np.nan, 10.6, 10.8, 11.0, 10.9],
            'high': [10.5, 10.6, 10.5, np.nan, 10.9, 10.8, 11.0, 11.2, 11.4, 11.3],
            'low': [9.8, 10.0, 9.9, 10.1, 10.3, 10.2, 10.4, np.nan, 10.8, 10.7],
            'close': [10.2, 10.1, 10.3, 10.5, 10.4, 10.6, 10.8, 11.0, 10.9, 11.1],
            'volume': [1000000, 1100000, 900000, 1200000, 1300000, 950000, 1050000, 1150000, 1250000, 1350000],
            'amount': [10200000, 11100000, 9090000, 12600000, 13520000, 9880000, 11130000, 12650000, 13630000, 14985000],
            'turn': [1.2, 1.3, 1.1, 1.4, 1.5, 1.1, 1.2, 1.3, 1.4, 1.5],
            'pctChg': [2.0, -1.0, 2.0, 1.9, -1.0, 1.9, 1.9, 1.9, -0.9, 1.8]
        }
        return pd.DataFrame(data)

    def test_load_stock_data(self, temp_data_dir, sample_stock_data):
        """测试加载股票数据"""
        # 保存测试数据
        stock_file = os.path.join(temp_data_dir, '600000.csv')
        sample_stock_data.to_csv(stock_file, index=False)

        # 测试加载
        preprocessor = DataPreprocessor(data_dir=temp_data_dir)
        df = preprocessor.load_stock_data('600000')

        assert df is not None
        assert len(df) == 10
        assert 'close' in df.columns
        assert str(df['code'].iloc[0]) == '600000'

    def test_load_stock_data_not_found(self, temp_data_dir):
        """测试加载不存在的股票数据"""
        preprocessor = DataPreprocessor(data_dir=temp_data_dir)
        df = preprocessor.load_stock_data('999999')

        assert df is None

    def test_calculate_returns(self, sample_stock_data):
        """测试计算收益率"""
        preprocessor = DataPreprocessor()
        df = preprocessor.calculate_returns(sample_stock_data)

        assert 'returns' in df.columns
        # 验证收益率计算: (close[i] - close[i-1]) / close[i-1]
        expected_returns = (sample_stock_data['close'].iloc[1:].values - 
                          sample_stock_data['close'].iloc[:-1].values) / \
                         sample_stock_data['close'].iloc[:-1].values
        np.testing.assert_array_almost_equal(
            df['returns'].iloc[1:].values, 
            expected_returns
        )

    def test_calculate_volatility(self, sample_stock_data):
        """测试计算波动率"""
        preprocessor = DataPreprocessor()
        df = preprocessor.calculate_returns(sample_stock_data)
        volatility = preprocessor.calculate_volatility(df, window=5)

        assert isinstance(volatility, (float, np.floating))
        # 验证波动率是标准差
        expected_vol = df['returns'].iloc[-5:].std()
        assert abs(volatility - expected_vol) < 0.0001

    def test_fill_missing(self, sample_stock_with_missing):
        """测试填充缺失值"""
        preprocessor = DataPreprocessor()
        df = preprocessor.fill_missing(sample_stock_with_missing)

        # 验证没有缺失值
        assert df['open'].isna().sum() == 0
        assert df['high'].isna().sum() == 0
        assert df['low'].isna().sum() == 0

        # 验证填充的是前向填充
        # 第二个open应该是10.0 (forward fill from first)
        assert df['open'].iloc[1] == 10.0

    def test_process_all_stocks(self, temp_data_dir, sample_stock_data):
        """测试处理所有股票"""
        # 创建多个测试股票文件
        for code in ['600000', '600001', '600002']:
            stock_data = sample_stock_data.copy()
            stock_data['code'] = code
            stock_file = os.path.join(temp_data_dir, f'{code}.csv')
            stock_data.to_csv(stock_file, index=False)

        preprocessor = DataPreprocessor(data_dir=temp_data_dir)
        results = preprocessor.process_all_stocks()

        assert len(results) == 3
        assert '600000' in results
        assert '600001' in results
        assert '600002' in results
        assert 'returns' in results['600000'].columns
        assert 'volatility' in results['600000'].columns

    def test_process_all_stocks_with_missing(self, temp_data_dir, sample_stock_with_missing):
        """测试处理包含缺失值的股票数据"""
        for code in ['600000', '600001']:
            stock_file = os.path.join(temp_data_dir, f'{code}.csv')
            sample_stock_with_missing.to_csv(stock_file, index=False)

        preprocessor = DataPreprocessor(data_dir=temp_data_dir)
        results = preprocessor.process_all_stocks()

        # 验证缺失值已填充
        for code in ['600000', '600001']:
            assert results[code]['open'].isna().sum() == 0
            assert results[code]['high'].isna().sum() == 0
            assert results[code]['low'].isna().sum() == 0

    def test_process_all_stocks_empty_dir(self, temp_data_dir):
        """测试处理空目录"""
        preprocessor = DataPreprocessor(data_dir=temp_data_dir)
        results = preprocessor.process_all_stocks()

        assert len(results) == 0
