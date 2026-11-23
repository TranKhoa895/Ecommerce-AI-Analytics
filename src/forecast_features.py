"""Hàm dùng chung cho 3b_train_forecasting.py và 4_batch_forecast.py.

Dự báo ở mức TỔNG DOANH THU TOÀN SÀN THEO NGÀY (một chuỗi thời gian duy nhất).
Bảng time_series_features trong SQLite lưu theo từng SKU, nên ở đây cộng gộp theo ngày
rồi mới tạo đặc trưng lag / rolling mean.
"""
import numpy as np
import pandas as pd

FEATURE_COLS = ['lag_1', 'lag_7', 'lag_30', 'rolling_mean_7', 'rolling_mean_30']


def load_daily_revenue(conn) -> pd.Series:
    """Tổng doanh thu mỗi ngày (cộng gộp mọi SKU), có đủ mọi ngày liên tục."""
    df = pd.read_sql_query(
        """
        SELECT Date, SUM(Daily_Revenue) AS Daily_Revenue
        FROM time_series_features
        GROUP BY Date
        ORDER BY Date
        """,
        conn,
    )
    df['Date'] = pd.to_datetime(df['Date'])
    s = df.set_index('Date')['Daily_Revenue'].astype(float).sort_index()
    # Ngày không có giao dịch được điền 0 để các lag luôn đúng khoảng cách ngày
    full_index = pd.date_range(s.index.min(), s.index.max(), freq='D')
    return s.reindex(full_index, fill_value=0.0)


def build_features(s: pd.Series) -> pd.DataFrame:
    """Tạo lag / rolling mean chỉ từ các ngày TRƯỚC ngày cần dự báo (không rò rỉ)."""
    df = pd.DataFrame({'Daily_Revenue': s})
    df['lag_1'] = s.shift(1)
    df['lag_7'] = s.shift(7)
    df['lag_30'] = s.shift(30)
    df['rolling_mean_7'] = s.shift(1).rolling(7).mean()
    df['rolling_mean_30'] = s.shift(1).rolling(30).mean()
    return df.dropna()


def next_day_features(history) -> pd.DataFrame:
    """Đặc trưng cho ngày kế tiếp từ danh sách doanh thu đã có (dùng cho dự báo đệ quy)."""
    return pd.DataFrame([{
        'lag_1': history[-1],
        'lag_7': history[-7],
        'lag_30': history[-30],
        'rolling_mean_7': float(np.mean(history[-7:])),
        'rolling_mean_30': float(np.mean(history[-30:])),
    }])[FEATURE_COLS]


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error (%): tổng sai số tuyệt đối / tổng doanh thu thực."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.abs(y_true - y_pred).sum() / np.abs(y_true).sum() * 100.0)