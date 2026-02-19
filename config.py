import os

# 数据配置
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
FEATURES_DIR = os.path.join(os.path.dirname(__file__), 'features')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Baostock配置
BAOSTOCK_USER = None  # 无需登录
BAOSTOCK_PASSWORD = None

# 股票池：A股主板（沪市600、601、603开头，深市000、001、002、003开头）
SHANGHAI_PREFIX = ['600', '601', '603']
SHENZHEN_PREFIX = ['000', '001', '002', '003']

# 日期范围
START_DATE = '2010-01-01'
END_DATE = '2024-12-31'

# 回测配置
INITIAL_CAPITAL = 100000  # 初始资金10万元
COMMISSION_RATE = 0.00025  # 万2.5
MIN_COMMISSION = 5.0  # 最低5元
STAMP_TAX_RATE = 0.001  # 印花税千1
SLIPPAGE = 0.001  # 滑点0.1%
