import pytest
import pandas as pd
from data.downloader import StockDownloader
import config


def test_downloader_initialization():
    """测试下载器初始化"""
    downloader = StockDownloader()
    assert downloader.start_date == config.START_DATE
    assert downloader.end_date == config.END_DATE


def test_get_stock_list():
    """测试获取股票列表"""
    downloader = StockDownloader()
    stocks = downloader.get_stock_list()
    assert len(stocks) > 0
    # 验证股票代码格式
    assert all(s.startswith(tuple(config.SHANGHAI_PREFIX + config.SHENZHEN_PREFIX)) for s in stocks)
