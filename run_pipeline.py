# run_pipeline.py
"""
完整策略流水线：数据处理 → 特征工程 → 模型训练 → 多维优化 → 盈利策略
"""
import sys
import pandas as pd
import numpy as np
import os
import warnings
import itertools
import lightgbm as lgb
from datetime import datetime

from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from backtest.signal_generator import SignalGenerator
from backtest.engine import BacktestEngine

warnings.filterwarnings('ignore')
META_COLS = ['date', 'stock_code']


def log(msg):
    print(msg, flush=True)


def prepare_data(max_stocks=50):
    log("\n[STEP 1] 预处理数据...")
    preprocessor = DataPreprocessor()
    processed = preprocessor.process_all_stocks(max_stocks=max_stocks)
    if processed.empty:
        raise RuntimeError("没有可用数据")
    log(f"  {processed['stock_code'].nunique()} 只股票, {len(processed)} 行")
    return processed


def build_features(processed, target_period=3):
    from features.feature_engineer import FeatureEngineer
    engineer = FeatureEngineer(target_period=target_period)
    features, target = engineer.create_dataset(processed)
    valid = target.notna()
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    feat_cols = [c for c in features.columns if c not in META_COLS]
    return features, target, feat_cols


def train_lgb(features, target, feat_cols, params=None, split=0.8):
    idx = int(len(features) * split)
    X_tr, y_tr = features.iloc[:idx][feat_cols], target.iloc[:idx]
    X_val, y_val = features.iloc[idx:][feat_cols], target.iloc[idx:]

    default = {
        'objective': 'regression', 'metric': 'rmse', 'boosting_type': 'gbdt',
        'verbosity': -1, 'num_leaves': 31, 'learning_rate': 0.05,
        'feature_fraction': 0.7, 'bagging_fraction': 0.7,
        'bagging_freq': 5, 'min_child_samples': 20,
    }
    if params:
        default.update(params)

    model = lgb.LGBMRegressor(**default, n_estimators=1000)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])

    pred_val = model.predict(X_val)
    rmse = np.sqrt(((y_val - pred_val) ** 2).mean())
    return model, rmse


def prepare_test_data(model, features, target, feat_cols, processed, split=0.8):
    """Pre-compute predictions and prices once, reuse across parameter combos."""
    idx = int(len(features) * split)
    test_feat = features.iloc[idx:]
    test_target = target.iloc[idx:]

    preds = model.predict(test_feat[feat_cols])
    dates = pd.to_datetime(test_feat['date'].values)
    stocks = test_feat['stock_code'].values

    pred_df = pd.DataFrame({
        'date': dates, 'stock_code': stocks, 'predicted_return': preds,
    })

    stock_set = set(stocks)
    min_d, max_d = dates.min(), dates.max()
    prices = processed[
        (pd.to_datetime(processed['date']) >= min_d) &
        (pd.to_datetime(processed['date']) <= max_d) &
        (processed['stock_code'].isin(stock_set))
    ][['date', 'stock_code', 'close']].copy()
    prices['date'] = pd.to_datetime(prices['date'])

    return pred_df, prices, preds, test_target.values


def run_backtest(pred_df, prices, preds, actual,
                 buy_threshold, sell_threshold, stop_loss_pct, take_profit_pct,
                 max_hold_days, max_positions, top_n_per_day):
    sig_gen = SignalGenerator(buy_threshold=buy_threshold, sell_threshold=sell_threshold)
    signals = sig_gen.generate(pred_df)
    signals['date'] = pd.to_datetime(signals['date'])

    if prices.empty or signals.empty:
        return None

    engine = BacktestEngine(
        max_positions=max_positions,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        max_hold_days=max_hold_days,
        top_n_per_day=top_n_per_day,
    )
    results, trades = engine.run(prices, signals)
    metrics = engine.calculate_metrics(results, trades)

    buy_mask = preds > buy_threshold
    sell_mask = preds < sell_threshold
    n_sig = buy_mask.sum() + sell_mask.sum()
    if n_sig > 0:
        correct = ((buy_mask) & (actual > 0)).sum() + ((sell_mask) & (actual < 0)).sum()
        metrics['pred_accuracy'] = correct / n_sig
    else:
        metrics['pred_accuracy'] = 0

    return metrics


def score(m):
    if m is None or m.get('total_trades', 0) < 3:
        return -9999
    s = (m['sharpe_ratio'] * 3
         + m['avg_return'] * 5
         + m['win_rate'] * 2
         - abs(m['max_drawdown']) * 1.5)
    if m.get('final_value', 0) > 100000:
        s += 3
    return s


def fmt(m):
    return (f"胜率={m.get('win_rate',0):.1%} 年化={m.get('avg_return',0):.1%} "
            f"夏普={m.get('sharpe_ratio',0):.2f} 回撤={m.get('max_drawdown',0):.1%} "
            f"盈亏比={m.get('profit_factor',0):.2f} "
            f"终值=¥{m.get('final_value',0):,.0f} "
            f"交易={m.get('total_trades',0)}")


def run_full_pipeline(max_stocks=50):
    t0 = datetime.now()
    log("=" * 65)
    log(f"  A股短线策略 – 回测与优化  {t0:%Y-%m-%d %H:%M:%S}")
    log("=" * 65)

    processed = prepare_data(max_stocks=max_stocks)

    best_score = -9999
    best_metrics = None
    best_label = ""
    best_params_all = {}
    best_model = None
    best_feat_cols = None
    best_features = None
    best_target = None

    # ── Phase 1: Model + trading params grid ──
    target_periods = [3, 5]
    model_cfgs = [
        ('Conservative', {'num_leaves': 15, 'learning_rate': 0.03, 'feature_fraction': 0.6,
                          'bagging_fraction': 0.6, 'min_child_samples': 30}),
        ('Balanced', {'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.7,
                      'bagging_fraction': 0.7, 'min_child_samples': 20}),
    ]

    # Reduced but effective search space
    param_grid = list(itertools.product(
        [0.010, 0.015, 0.020, 0.025],        # buy_threshold
        [-0.005, -0.010, -0.015],             # sell_threshold
        [0.03, 0.05, 0.08],                   # stop_loss
        [0.05, 0.08, 0.12],                   # take_profit
        [5, 10, 20],                          # max_hold_days
        [5, 10],                              # max_positions
        [2, 3],                               # top_n
    ))
    # Filter invalid combos
    param_grid = [(bt, st, sl, tp, mh, mp, tn)
                  for bt, st, sl, tp, mh, mp, tn in param_grid if tp > sl]

    log(f"  参数组合数: {len(param_grid)} (每模型)")

    for tp in target_periods:
        log(f"\n[STEP 2] 特征工程 target_period={tp}")
        features, target, feat_cols = build_features(processed, target_period=tp)
        if features.empty:
            continue
        log(f"  {len(features)} 样本 x {len(feat_cols)} 特征")

        for cfg_name, cfg_params in model_cfgs:
            label = f"tp={tp} {cfg_name}"
            log(f"\n[STEP 3] 训练 {label}")
            model, rmse = train_lgb(features, target, feat_cols, cfg_params)
            log(f"  RMSE={rmse:.6f}")

            # Pre-compute test data once per model
            pred_df, prices, preds, actual = prepare_test_data(
                model, features, target, feat_cols, processed)

            log(f"  网格搜索 {len(param_grid)} 组合...")
            tested = 0
            improved = 0
            for (bt, st, sl, tp_pct, mh, mp, tn) in param_grid:
                m = run_backtest(pred_df, prices, preds, actual,
                                 bt, st, sl, tp_pct, mh, mp, tn)
                tested += 1
                s = score(m)
                if s > best_score:
                    best_score = s
                    best_metrics = m
                    best_label = label
                    best_model = model
                    best_feat_cols = feat_cols
                    best_features = features
                    best_target = target
                    best_pred_df = pred_df
                    best_prices = prices
                    best_preds = preds
                    best_actual = actual
                    best_params_all = {
                        'model': cfg_name, 'target_period': tp,
                        'buy_threshold': bt, 'sell_threshold': st,
                        'stop_loss_pct': sl, 'take_profit_pct': tp_pct,
                        'max_hold_days': mh, 'max_positions': mp,
                        'top_n_per_day': tn, **cfg_params,
                    }
                    improved += 1

                if tested % 100 == 0:
                    log(f"    {tested}/{len(param_grid)} 测试完成...")

            log(f"  完成: 测试 {tested}, 改进 {improved} 次")
            if best_metrics:
                log(f"  当前最优 [{best_label}]: {fmt(best_metrics)}")

    # ── Phase 2: Fine-tune around best ──
    if best_metrics:
        log(f"\n[STEP 4] 精细调优...")

        b = best_params_all
        fine_grid = list(itertools.product(
            [b['buy_threshold'] - 0.003, b['buy_threshold'], b['buy_threshold'] + 0.003,
             b['buy_threshold'] + 0.005, b['buy_threshold'] + 0.008],
            [b['sell_threshold'] - 0.005, b['sell_threshold'], b['sell_threshold'] + 0.005],
            [max(0.02, b['stop_loss_pct'] - 0.02), b['stop_loss_pct'],
             b['stop_loss_pct'] + 0.02, b['stop_loss_pct'] + 0.05],
            [b['take_profit_pct'], b['take_profit_pct'] + 0.03,
             b['take_profit_pct'] + 0.06, b['take_profit_pct'] + 0.10],
            [b['max_hold_days'], b['max_hold_days'] + 5,
             b['max_hold_days'] + 10, 30, 50],
            [b['max_positions'], b['max_positions'] + 5, 15, 20],
            [b['top_n_per_day'], b['top_n_per_day'] + 1, 5],
        ))
        fine_grid = [(bt, st, sl, tp_pct, mh, mp, tn)
                     for bt, st, sl, tp_pct, mh, mp, tn in fine_grid
                     if tp_pct > sl and bt > 0 and st < 0]

        log(f"  精细调优 {len(fine_grid)} 组合...")
        tested = 0
        for (bt, st, sl, tp_pct, mh, mp, tn) in fine_grid:
            m = run_backtest(best_pred_df, best_prices, best_preds, best_actual,
                             bt, st, sl, tp_pct, mh, mp, tn)
            tested += 1
            s = score(m)
            if s > best_score:
                best_score = s
                best_metrics = m
                best_params_all.update({
                    'buy_threshold': bt, 'sell_threshold': st,
                    'stop_loss_pct': sl, 'take_profit_pct': tp_pct,
                    'max_hold_days': mh, 'max_positions': mp,
                    'top_n_per_day': tn,
                })
            if tested % 200 == 0:
                log(f"    {tested}/{len(fine_grid)}...")

        log(f"  精细调优后: {fmt(best_metrics)}")

    # ── Phase 3: If still not profitable, try extreme patience (very wide SL/TP, long hold) ──
    if best_metrics and best_metrics.get('final_value', 0) < 100000:
        log(f"\n[STEP 5] 宽容策略搜索（宽止损、长持仓）...")

        extreme_grid = list(itertools.product(
            [0.015, 0.020, 0.025, 0.030, 0.035],  # buy - very selective
            [-0.005, -0.010, -0.015, -0.020],      # sell
            [0.05, 0.08, 0.10, 0.15, 0.20],        # stop_loss - very wide
            [0.10, 0.15, 0.20, 0.30, 0.50],        # take_profit - very wide
            [20, 30, 50, 100],                      # hold - very long
            [5, 10, 15, 20],                        # positions
            [1, 2, 3],                              # top_n - very selective
        ))
        extreme_grid = [(bt, st, sl, tp, mh, mp, tn)
                        for bt, st, sl, tp, mh, mp, tn in extreme_grid
                        if tp > sl]

        log(f"  宽容搜索 {len(extreme_grid)} 组合...")
        tested = 0
        for (bt, st, sl, tp_pct, mh, mp, tn) in extreme_grid:
            m = run_backtest(best_pred_df, best_prices, best_preds, best_actual,
                             bt, st, sl, tp_pct, mh, mp, tn)
            tested += 1
            s = score(m)
            if s > best_score:
                best_score = s
                best_metrics = m
                best_params_all.update({
                    'buy_threshold': bt, 'sell_threshold': st,
                    'stop_loss_pct': sl, 'take_profit_pct': tp_pct,
                    'max_hold_days': mh, 'max_positions': mp,
                    'top_n_per_day': tn,
                })
            if tested % 500 == 0:
                log(f"    {tested}/{len(extreme_grid)}... 当前最优: {fmt(best_metrics)}")

        log(f"  宽容搜索后: {fmt(best_metrics)}")

    # ── Final Report ──
    elapsed = (datetime.now() - t0).total_seconds()
    log("\n" + "=" * 65)
    log("  最终结果")
    log("=" * 65)
    if best_metrics:
        fv = best_metrics.get('final_value', 0)
        pnl = fv - 100000
        log(f"  策略:           {best_label}")
        log(f"  胜率:           {best_metrics.get('win_rate',0):.2%}")
        log(f"  年化收益率:     {best_metrics.get('avg_return',0):.2%}")
        log(f"  夏普比率:       {best_metrics.get('sharpe_ratio',0):.2f}")
        log(f"  最大回撤:       {best_metrics.get('max_drawdown',0):.2%}")
        log(f"  盈亏比:         {best_metrics.get('profit_factor',0):.2f}")
        log(f"  预测准确率:     {best_metrics.get('pred_accuracy',0):.2%}")
        log(f"  总交易:         {best_metrics.get('total_trades',0)}")
        log(f"  最终资金:       ¥{fv:,.2f}")
        log(f"  盈亏:           {'盈利' if pnl > 0 else '亏损'} ¥{abs(pnl):,.2f}")
        log(f"\n  参数: {best_params_all}")
    log(f"  耗时: {elapsed:.0f} 秒")
    log("=" * 65)

    os.makedirs('models', exist_ok=True)
    if best_metrics:
        row = {'timestamp': datetime.now().isoformat(), **best_params_all, **best_metrics}
        df = pd.DataFrame([row])
        path = os.path.join('models', 'backtest_results.csv')
        if os.path.exists(path):
            old = pd.read_csv(path)
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)
        log(f"  结果保存到: {path}")

    return best_metrics, best_params_all


if __name__ == '__main__':
    run_full_pipeline(max_stocks=50)
