import os
import time
import baostock as bs
import pandas as pd
import config


class StockDownloader:
    def __init__(self, start_date=None, end_date=None):
        self.start_date = start_date or config.START_DATE
        self.end_date = end_date or config.END_DATE
        self.shanghai_prefix = config.SHANGHAI_PREFIX
        self.shenzhen_prefix = config.SHENZHEN_PREFIX
        self.data_dir = config.DATA_DIR
        self._logged_in = False

    def login(self):
        if not self._logged_in:
            try:
                lg = bs.login()
            except Exception as e:
                raise RuntimeError(f"Baostock connection failed: {e}")
            if lg.error_code != '0':
                raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
            self._logged_in = True

    def logout(self):
        if self._logged_in:
            bs.logout()
            self._logged_in = False

    def __enter__(self):
        self.login()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logout()

    def get_stock_list(self):
        self.login()
        rs = bs.query_stock_basic()
        stock_list = []
        while rs.next():
            stock_list.append(rs.get_row_data())
        df = pd.DataFrame(stock_list, columns=rs.fields)
        codes = df['code'].tolist()
        filtered = [c.replace('sh.', '').replace('sz.', '') for c in codes 
                   if c.startswith(('sh.', 'sz.')) and 
                   any(c.replace('sh.', '').replace('sz.', '').startswith(p) 
                       for p in self.shanghai_prefix + self.shenzhen_prefix)]
        return sorted(set(filtered))

    def download_stock_data(self, stock_code):
        self.login()
        rs = bs.query_history_k_data_plus(
            stock_code,
            "date,code,open,high,low,close,volume,amount,turn,pctChg",
            start_date=self.start_date,
            end_date=self.end_date,
            frequency="d",
            adjustflag="3"
        )
        data_list = []
        while rs.next():
            data_list.append(rs.get_row_data())
        df = pd.DataFrame(data_list, columns=rs.fields)
        df['date'] = pd.to_datetime(df['date'])
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def download_all(self, max_stocks=None):
        os.makedirs(self.data_dir, exist_ok=True)
        stocks = self.get_stock_list()
        if max_stocks:
            stocks = stocks[:max_stocks]
        for i, stock in enumerate(stocks):
            df = self.download_stock_data(stock)
            file_path = os.path.join(self.data_dir, f"{stock}.csv")
            df.to_csv(file_path, index=False)
            time.sleep(0.5)
            if (i + 1) % 100 == 0:
                print(f"Downloaded {i + 1}/{len(stocks)}")
        print(f"Total: {len(stocks)} stocks")
