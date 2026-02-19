# main.py
import sys
import argparse
from data.downloader import StockDownloader
from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from models.trainer import ModelTrainer
from optimization.optimizer import StrategyOptimizer
from backtest.signal_generator import SignalGenerator
from backtest.engine import BacktestEngine

def main():
    parser = argparse.ArgumentParser(description='A股短线策略回测系统')
    parser.add_argument('--mode', choices=['download', 'process', 'train', 'backtest', 'optimize', 'full'],
                       default='full', help='运行模式')
    parser.add_argument('--max-stocks', type=int, default=50, help='最大股票数量（测试用）')
    parser.add_argument('--target-period', type=int, default=3, help='目标持有天数')
    parser.add_argument('--initial-capital', type=float, default=100000, help='初始资金')
    
    args = parser.parse_args()
    
    if args.mode in ['download', 'full']:
        print("下载数据...")
        downloader = StockDownloader()
        downloaded = downloader.download_all(max_stocks=args.max_stocks)
        print(f"下载完成: {len(downloaded)}只股票")
    
    if args.mode in ['process', 'full']:
        print("处理数据...")
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.process_all_stocks(max_stocks=args.max_stocks)
        print(f"数据处理完成: {len(processed_data)}行")
    
    if args.mode in ['train', 'full']:
        print("训练模型...")
        # 这里需要加载处理后的数据
        # 简化处理，实际需要从文件加载
        print("训练模式需要已处理的数据")
    
    if args.mode in ['backtest', 'full']:
        print("回测策略...")
        # 需要模型和信号
        print("回测模式需要训练好的模型")
    
    if args.mode in ['optimize', 'full']:
        print("优化策略...")
        optimizer = StrategyOptimizer(initial_capital=args.initial_capital)
        print("优化器已初始化")
    
    print("完成！")

if __name__ == '__main__':
    main()
