import sqlite3

import numpy as np
import mlflow
import mlflow.lightgbm
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

from forecast_features import FEATURE_COLS, load_daily_revenue, build_features, wape


def demand_forecasting(db_path='ecommerce.db'):
    # 1. Cấu hình Tracking URI và Experiment trên MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("3.2_Demand_Forecasting_LightGBM")

    # 2. Tải tổng doanh thu theo ngày từ Feature Store và tạo đặc trưng
    conn = sqlite3.connect(db_path)
    daily_revenue = load_daily_revenue(conn)
    conn.close()

    # Bỏ các ngày đầu chuỗi chưa đủ 30 ngày lịch sử để tạo lag_30
    df = build_features(daily_revenue)

    X = df[FEATURE_COLS]
    # Dự báo trực tiếp doanh thu (không dùng log1p): khoảng 18% số ngày có doanh thu bằng 0
    # (hầu hết là thứ Bảy), biến đổi log làm mô hình dự báo lệch thấp khi đưa về thang gốc.
    y = df['Daily_Revenue']

    # 3. Kiểm định theo thời gian (3 folds): luôn huấn luyện trên quá khứ, kiểm tra trên tương lai
    tscv = TimeSeriesSplit(n_splits=3)

    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 15,
        'max_depth': 4,
        'random_state': 42,
        'verbose': -1,
    }

    scores = {'rmse': [], 'mae': [], 'wape': []}
    base_scores = {'mae': [], 'wape': []}  # baseline: doanh thu hôm nay = cùng thứ tuần trước (lag_7)

    with mlflow.start_run(run_name="LightGBM_TotalDailyRevenue_TimeSeriesSplit"):
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train)

            preds = np.clip(model.predict(X_val), a_min=0, a_max=None)

            scores['rmse'].append(root_mean_squared_error(y_val, preds))
            scores['mae'].append(mean_absolute_error(y_val, preds))
            scores['wape'].append(wape(y_val, preds))

            base_preds = X_val['lag_7'].values
            base_scores['mae'].append(mean_absolute_error(y_val, base_preds))
            base_scores['wape'].append(wape(y_val, base_preds))

        avg = {k: float(np.mean(v)) for k, v in scores.items()}
        base_avg = {k: float(np.mean(v)) for k, v in base_scores.items()}

        # Log Parameters & Metrics lên MLflow
        mlflow.log_params(params)
        mlflow.log_param("n_training_days", len(df))
        mlflow.log_metric("avg_rmse", avg['rmse'])
        mlflow.log_metric("avg_mae", avg['mae'])
        mlflow.log_metric("avg_wape_pct", avg['wape'])
        mlflow.log_metric("baseline_lag7_mae", base_avg['mae'])
        mlflow.log_metric("baseline_lag7_wape_pct", base_avg['wape'])

        # 4. Huấn luyện mô hình cuối cùng trên toàn bộ dữ liệu
        final_model = lgb.LGBMRegressor(**params)
        final_model.fit(X, y)
        mlflow.lightgbm.log_model(final_model, name="lightgbm_forecast_model")

        print(f"Số ngày huấn luyện: {len(df):,} ngày "
              f"({df.index.min().date()} -> {df.index.max().date()})")
        print("Kết quả trung bình 3 folds (doanh thu tổng theo ngày):")
        print(f"  LightGBM         | RMSE: {avg['rmse']:,.2f} | MAE: {avg['mae']:,.2f} | WAPE: {avg['wape']:.1f}%")
        print(f"  Baseline (lag 7) | MAE: {base_avg['mae']:,.2f} | WAPE: {base_avg['wape']:.1f}%")
        print("Đã ghi nhận thành công mô hình Dự báo Nhu cầu lên MLflow!")


if __name__ == "__main__":
    demand_forecasting()