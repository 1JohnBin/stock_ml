# run_pipeline.py
"""
完整策略流水线执行脚本
"""
import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime

from data.downloader import StockDownloader
from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from models.trainer import ModelTrainer
from optimization.optimizer import StrategyOptimizer
from backtest.signal_generator import SignalGenerator
from backtest.engine import BacktestEngine

def run_full_pipeline(max_stocks=100, target_period=3, initial_capital=100000):
    """运行完整策略流水线"""
    print("=" * 60)
    print("A股短线策略流水线开始")
    print("=" * 60)
    
    # 1. 下载数据
    print("\n[1/6] 下载数据...")
    downloader = StockDownloader()
    downloaded = downloader.download_all(max_stocks=max_stocks)
    print(f"下载完成: {len(downloaded)}只股票")
    
    # 2. 预处理数据
    print("\n[2/6] 预处理数据...")
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.process_all_stocks(max_stocks=max_stocks)
    print(f"数据处理完成: {len(processed_data)}行")
    
    # 保存处理后的数据
    processed_path = os.path.join('data', 'processed_data.csv')
    processed_data.to_csv(processed_path, index=False)
    print(f"数据已保存到: {processed_path}")
    
    # 3. 特征工程
    print("\n[3/6] 特征工程...")
    engineer = FeatureEngineer(target_period=target_period)
    features, target = engineer.create_dataset(processed_data)
    print(f"特征工程完成: {len(features)}个样本, {len(features.columns)}个特征")
    
    # 保存特征和目标
    features_path = os.path.join('features', 'features.csv')
    target_path = os.path.join('features', 'target.csv')
    features.to_csv(features_path, index=False)
    target.to_csv(target_path, index=False)
    print(f"特征已保存到: {features_path}")
    print(f"目标已保存到: {target_path}")
    
    # 4. 训练模型
    print("\n[4/6] 训练模型...")
    trainer = ModelTrainer()
    model, metrics = trainer.train(features, target, optimize=True)
    print(f"模型训练完成:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 5. 优化策略
    print("\n[5/6] 优化策略参数...")
    optimizer = StrategyOptimizer(initial_capital=initial_capital)
    best_params, best_score = optimizer.optimize_parameters(features, target, n_trials=50)
    print(f"参数优化完成:")
    print(f"  最佳胜率: {best_score:.2%}")
    print(f"  最佳参数: {best_params}")
    
    # 6. 回测评估
    print("\n[6/6] 回测评估...")
    # 生成预测
    predictions = model.predict(features)
    predictions_df = pd.DataFrame({
        'date': features.index,
        'stock_code': features['stock_code'] if 'stock_code' in features.columns else 'unknown',
        'predicted_return': predictions
    })
    
    # 生成信号
    signal_gen = SignalGenerator(
        buy_threshold=best_params.get('buy_threshold', 0.005),
        sell_threshold=best_params.get('sell_threshold', -0.003)
    )
    signals = signal_gen.generate(predictions_df)
    
    # 运行回测（需要价格数据）
    print("回测需要价格数据，跳过实际回测")
    
    print("\n" + "=" * 60)
    print("流水线完成！")
    print("=" * 60)
    
    return {
        'downloaded_stocks': downloaded,
        'processed_data_shape': processed_data.shape,
        'features_shape': features.shape,
        'model_metrics': metrics,
        'best_params': best_params,
        'best_score': best_score
    }

if __name__ == '__main__':
    # 测试运行（限制股票数量）
    results = run_full_pipeline(max_stocks=10, target_period=3, initial_capital=100000)
    print("\n结果汇总:")
    for key, value in results.items():
        print(f"{key}: {value}")
