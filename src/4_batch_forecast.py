import os
import sqlite3

import numpy as np
import pandas as pd
import lightgbm as lgb

from forecast_features import FEATURE_COLS, load_daily_revenue, build_features, next_day_features


def batch_forecasting(db_path='ecommerce.db', output_dir='data', forecast_days=30):
    print("BẮT ĐẦU CHẠY BATCH FORECAST SERVICE")

    # 1. Đảm bảo thư mục lưu dữ liệu đầu ra tồn tại
    os.makedirs(output_dir, exist_ok=True)

    # 2. Tải tổng doanh thu theo ngày từ Feature Store
    conn = sqlite3.connect(db_path)
    daily_revenue = load_daily_revenue(conn)
    df = build_features(daily_revenue)

    # 3. Huấn luyện LightGBM trên toàn bộ dữ liệu (cùng tham số với 3b_train_forecasting.py)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 15,
        'max_depth': 4,
        'random_state': 42,
        'verbose': -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(df[FEATURE_COLS], df['Daily_Revenue'])

    # 4. Dự báo đệ quy: dự báo của ngày hôm nay được dùng làm lag cho ngày kế tiếp
    # (sai số sẽ tích lũy dần khi dự báo xa hơn)
    revenue_history = [float(v) for v in daily_revenue.values]
    last_date = daily_revenue.index.max()

    print(f"Dữ liệu lịch sử đến ngày {last_date.date()}. "
          f"Đang tính dự báo đệ quy cho {forecast_days} ngày tiếp theo...")

    forecast_results = []
    for day_step in range(1, forecast_days + 1):
        X_next = next_day_features(revenue_history)

        pred_revenue = max(0.0, float(model.predict(X_next)[0]))  # không cho phép doanh thu âm
        revenue_history.append(pred_revenue)

        forecast_results.append({
            'Forecast_Date': (last_date + pd.Timedelta(days=day_step)).strftime('%Y-%m-%d'),
            'Forecasted_Revenue': round(pred_revenue, 2),
            'Lag_1': round(float(X_next['lag_1'].iloc[0]), 2),
            'Rolling_mean_7': round(float(X_next['rolling_mean_7'].iloc[0]), 2),
        })

    df_forecast = pd.DataFrame(forecast_results)

    # 5. Xuất kết quả và lưu vào DB
    parquet_path = os.path.join(output_dir, 'forecast.parquet')
    df_forecast.to_parquet(parquet_path, index=False)
    df_forecast.to_sql('daily_batch_forecasts', conn, if_exists='replace', index=False)
    conn.close()

    print("HOÀN THÀNH BATCH FORECAST")
    print(f"File Parquet lưu tại: {parquet_path}")
    print(f"Bảng SQL lưu tại: 'daily_batch_forecasts' trong {db_path}")
    print("\nPreview 10 ngày dự báo đầu tiên:")
    print(df_forecast.head(10).to_string(index=False))


if __name__ == "__main__":
    batch_forecasting()