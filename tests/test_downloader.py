import pytest
from data.downloader import StockDownloader
import config


def test_downloader_initialization():
    downloader = StockDownloader()
    assert downloader.start_date == config.START_DATE
    assert downloader.end_date == config.END_DATE


def test_get_stock_list():
    downloader = StockDownloader()
    stocks = downloader.get_stock_list()
    assert len(stocks) > 0
    assert all(s.startswith(tuple(config.SHANGHAI_PREFIX + config.SHENZHEN_PREFIX)) for s in stocks)
