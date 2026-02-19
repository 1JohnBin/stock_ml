# models/trainer.py
import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna
import joblib
import os
from config import MODELS_DIR


class ModelTrainer:
    def __init__(self, model_dir=MODELS_DIR):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def train_test_split_time(self, X, y, test_size=0.2):
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        return X_train, X_test, y_train, y_test

    def objective(self, trial, X_train, y_train, X_val, y_val):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'verbosity': -1
        }

        model = lgb.LGBMRegressor(**params, n_estimators=100)
        model.fit(X_train, y_train,
                 eval_set=[(X_val, y_val)],
                 callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])

        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        return rmse

    def train(self, X, y, optimize=True):
        X_train, X_val, y_train, y_val = self.train_test_split_time(X, y, test_size=0.2)

        if optimize:
            study = optuna.create_study(direction='minimize')
            study.optimize(
                lambda trial: self.objective(trial, X_train, y_train, X_val, y_val),
                n_trials=50,
                timeout=3600
            )

            best_params = study.best_params
            best_params.update({
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'verbosity': -1
            })
        else:
            best_params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.1,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'min_child_samples': 20,
                'verbosity': -1
            }

        model = lgb.LGBMRegressor(**best_params, n_estimators=1000)
        model.fit(X_train, y_train,
                 eval_set=[(X_val, y_val)],
                 callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])

        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)

        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_val)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'val_mae': mean_absolute_error(y_val, y_pred_val),
            'train_r2': r2_score(y_train, y_pred_train),
            'val_r2': r2_score(y_val, y_pred_val)
        }

        model_path = os.path.join(self.model_dir, 'lgb_model.pkl')
        joblib.dump(model, model_path)

        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        importance_path = os.path.join(self.model_dir, 'feature_importance.csv')
        importance.to_csv(importance_path, index=False)

        return model, metrics

    def load_model(self, model_name='lgb_model.pkl'):
        model_path = os.path.join(self.model_dir, model_name)
        if os.path.exists(model_path):
            return joblib.load(model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
