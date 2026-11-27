"""
3a_train_rfm_kmeans.py - Phân khúc khách hàng bằng K-Means trên đặc trưng RFM.

Đầu vào : bảng `rfm_segmentation` trong ecommerce.db
          (CustomerID, Recency, Frequency, Monetary - giá trị GỐC, chưa log)
Đầu ra  : - bảng `rfm_kmeans_clusters`: giữ nguyên cấu trúc cũ (thêm cột Cluster_KMeans)
          - bảng `rfm_cluster_profile` : quy mô, tỷ trọng doanh thu, trung bình R/F/M từng cụm
          - models/rfm_scaler.joblib, models/rfm_kmeans.joblib, models/rfm_cluster_profile.csv
          - các run trong MLflow (mlflow.db)

Chạy từ THƯ MỤC GỐC dự án (vì đường dẫn ecommerce.db và mlflow.db là tương đối):
    python src/3a_train_rfm_kmeans.py
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DB_PATH = "ecommerce.db"
MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "3.1_RFM_Customer_Clustering"
K_CANDIDATES = [3, 4, 5]
RANDOM_STATE = 42
MODEL_DIR = Path("models")
RFM_COLS = ["Recency", "Frequency", "Monetary"]


def load_rfm(conn):
    """Đọc bảng RFM từ Feature Store và kiểm tra dữ liệu trước khi huấn luyện."""
    df = pd.read_sql_query(
        "SELECT CustomerID, Recency, Frequency, Monetary FROM rfm_segmentation", conn
    )
    if df.empty:
        raise ValueError(
            "Bảng rfm_segmentation rỗng. Hãy chạy 1_data_processing.py và "
            "2_feature_store.py trước."
        )
    if df[RFM_COLS].isna().any().any():
        raise ValueError("RFM có giá trị thiếu (NaN).")
    if (df[RFM_COLS] < 0).any().any():
        raise ValueError(
            "RFM có giá trị âm: log1p sẽ lỗi. Kiểm tra lại bước làm sạch đơn hủy/trả."
        )
    if df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID bị trùng: mỗi khách hàng chỉ được có 1 dòng RFM.")
    return df


def build_cluster_profile(df, label_col="Cluster_KMeans"):
    """Thống kê từng cụm trên giá trị RFM GỐC (chưa log) để đọc X% khách / Y% doanh thu."""
    profile = (
        df.groupby(label_col)
        .agg(
            customers=("CustomerID", "count"),
            revenue=("Monetary", "sum"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
        )
        .reset_index()
    )
    profile["pct_customers"] = (profile["customers"] / profile["customers"].sum() * 100).round(1)
    profile["pct_revenue"] = (profile["revenue"] / profile["revenue"].sum() * 100).round(1)
    return profile


def suggest_labels(profile, label_col="Cluster_KMeans"):
    """
    Gợi ý nhãn nghiệp vụ khi K = 3 (CẦN KIỂM TRA BẰNG MẮT trước khi đưa vào CV):
      - Inactive      : cụm có Recency trung bình cao nhất (lâu không quay lại)
      - VIP/Champions : trong 2 cụm còn lại, cụm có Monetary trung bình cao nhất
      - Regulars      : cụm còn lại
    K khác 3 thì giữ tên Cluster_<số>.
    """
    clusters = [int(c) for c in profile[label_col]]
    if len(clusters) != 3:
        return {c: f"Cluster_{c}" for c in clusters}

    inactive = int(profile.loc[profile["avg_recency"].idxmax(), label_col])
    rest = profile[profile[label_col] != inactive]
    vip = int(rest.loc[rest["avg_monetary"].idxmax(), label_col])

    labels = {c: "Regulars" for c in clusters}
    labels[inactive] = "Inactive"
    labels[vip] = "VIP/Champions"
    return labels


def rfm_clustering(db_path=DB_PATH):
    # 1. Khởi tạo Tracking URI (SQLite Local DB) và Experiment cho MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with closing(sqlite3.connect(db_path)) as conn:
        # 2. Đọc và kiểm tra dữ liệu RFM từ Feature Store
        df_rfm = load_rfm(conn)
        print(f"HUẤN LUYỆN K-MEANS CLUSTERING (TỔNG SỐ MẪU: {len(df_rfm):,})")

        # 3. Tiền xử lý: log1p giảm độ lệch, sau đó StandardScaler
        X_log = np.log1p(df_rfm[RFM_COLS])
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_log)

        # 4. Thử các K khác nhau, log vào MLflow, chọn K có silhouette cao nhất
        best = {"k": None, "silhouette": -1.0, "model": None, "labels": None}
        for k in K_CANDIDATES:
            with mlflow.start_run(run_name=f"KMeans_K_{k}"):
                kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
                labels = kmeans.fit_predict(X_scaled)
                sil_score = silhouette_score(X_scaled, labels)
                inertia = kmeans.inertia_

                mlflow.log_param("k_clusters", k)
                mlflow.log_param("transformation", "log1p")
                mlflow.log_param("scaler", "StandardScaler")
                mlflow.log_param("random_state", RANDOM_STATE)
                mlflow.log_metric("silhouette_score", sil_score)  # metric, không phải param
                mlflow.log_metric("inertia", inertia)
                mlflow.sklearn.log_model(sk_model=kmeans, artifact_path=f"kmeans_k{k}_model")

                print(f"-> K = {k} | Silhouette Score: {sil_score:.4f} | Inertia: {inertia:,.2f}")

                if sil_score > best["silhouette"]:
                    best.update(k=k, silhouette=sil_score, model=kmeans, labels=labels)

        # 5. Lưu kết quả phân cụm tối ưu + bảng profile từng cụm vào DB
        df_rfm["Cluster_KMeans"] = best["labels"]
        df_rfm.to_sql("rfm_kmeans_clusters", conn, if_exists="replace", index=False)

        profile = build_cluster_profile(df_rfm)
        profile.insert(1, "suggested_label", profile["Cluster_KMeans"].map(suggest_labels(profile)))
        profile.to_sql("rfm_cluster_profile", conn, if_exists="replace", index=False)

    # 6. Lưu scaler + model tốt nhất (để API áp dụng đúng tiền xử lý cho khách mới)
    MODEL_DIR.mkdir(exist_ok=True)
    scaler_path = MODEL_DIR / "rfm_scaler.joblib"
    model_path = MODEL_DIR / "rfm_kmeans.joblib"
    profile_path = MODEL_DIR / "rfm_cluster_profile.csv"
    joblib.dump(scaler, scaler_path)
    joblib.dump(best["model"], model_path)
    profile.to_csv(profile_path, index=False)

    with mlflow.start_run(run_name="KMeans_best_summary"):
        mlflow.log_param("best_k", best["k"])
        mlflow.log_metric("best_silhouette", best["silhouette"])
        for path in (scaler_path, model_path, profile_path):
            mlflow.log_artifact(str(path))

    print(f"\nKẾT QUẢ TỐI ƯU: K={best['k']} đạt Silhouette Score cao nhất: {best['silhouette']:.4f}")
    print("Đã lưu bảng 'rfm_kmeans_clusters' và 'rfm_cluster_profile' trong ecommerce.db")
    print(f"Đã lưu scaler/model/profile vào thư mục '{MODEL_DIR}/'\n")
    print(profile.to_string(index=False))


if __name__ == "__main__":
    rfm_clustering()