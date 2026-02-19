import os
import time
import akshare as ak
import pandas as pd
import config


class StockDownloader:
    def __init__(self, start_date=None, end_date=None):
        self.start_date = start_date or config.START_DATE
        self.end_date = end_date or config.END_DATE
        self.shanghai_prefix = config.SHANGHAI_PREFIX
        self.shenzhen_prefix = config.SHENZHEN_PREFIX
        self.data_dir = config.DATA_DIR

    def get_stock_list(self):
        df = ak.stock_zh_a_spot_em()
        codes = df['代码'].tolist()
        filtered = [c for c in codes
                    if any(c.startswith(p)
                           for p in self.shanghai_prefix + self.shenzhen_prefix)]
        return sorted(set(filtered))

    def download_stock_data(self, stock_code):
        start = self.start_date.replace('-', '')
        end = self.end_date.replace('-', '')
        df = ak.stock_zh_a_hist(
            symbol=stock_code,
            period="daily",
            start_date=start,
            end_date=end,
            adjust=""
        )
        if df.empty:
            return df

        df = df.rename(columns={
            '日期': 'date',
            '股票代码': 'code',
            '开盘': 'open',
            '最高': 'high',
            '最低': 'low',
            '收盘': 'close',
            '成交量': 'volume',
            '成交额': 'amount',
            '换手率': 'turn',
            '涨跌幅': 'pctChg',
        })

        keep_cols = ['date', 'code', 'open', 'high', 'low', 'close',
                     'volume', 'amount', 'turn', 'pctChg']
        df = df[[c for c in keep_cols if c in df.columns]]
        df['date'] = pd.to_datetime(df['date'])

        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def download_all(self, max_stocks=None):
        os.makedirs(self.data_dir, exist_ok=True)
        stocks = self.get_stock_list()
        if max_stocks:
            stocks = stocks[:max_stocks]
        downloaded = []
        for i, stock in enumerate(stocks):
            try:
                df = self.download_stock_data(stock)
                if not df.empty:
                    file_path = os.path.join(self.data_dir, f"{stock}.csv")
                    df.to_csv(file_path, index=False)
                    downloaded.append(stock)
            except Exception as e:
                print(f"Failed to download {stock}: {e}")
            time.sleep(0.3)
            if (i + 1) % 100 == 0:
                print(f"Downloaded {i + 1}/{len(stocks)}")
        print(f"Total: {len(downloaded)} stocks downloaded")
        return downloaded
