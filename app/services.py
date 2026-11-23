import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

DB_PATH = 'ecommerce.db'

# Tên nhóm theo mức độ giá trị của cụm (xem _build_rfm_model)
NAME_HIGH_VALUE = "High-Value/VIP Customers"
NAME_REGULAR = "Standard/Regular Customers"
NAME_AT_RISK = "At-Risk/Churned Customers"


class InferenceService:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._rfm_model = None  # cache: tính một lần ở lần gọi đầu tiên

    def _get_db_connection(self):
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------------ #
    # RECOMMENDER (3 tầng: Co-occurrence -> TF-IDF -> Popular fallback)
    # ------------------------------------------------------------------ #
    def recommend_items(self, stock_code: str, top_k: int = 5):
        # Bước làm sạch dữ liệu đã chuẩn hóa StockCode về chữ hoa, không khoảng trắng
        stock_code = str(stock_code).strip().upper()
        recommendations = []

        with closing(self._get_db_connection()) as conn:
            # TẦNG 1: Co-occurrence (sản phẩm hay được mua kèm cùng giỏ hàng)
            query_co = """
                SELECT StockCode_B AS stock_code, Co_Occurrence_Count AS score
                FROM recommender_co_occurrence
                WHERE StockCode_A = ?
                ORDER BY Co_Occurrence_Count DESC
                LIMIT ?
            """
            df_co = pd.read_sql_query(query_co, conn, params=(stock_code, top_k))
            if not df_co.empty:
                for _, row in df_co.iterrows():
                    recommendations.append({
                        "stock_code": str(row['stock_code']),
                        "score": float(row['score']),
                        "strategy": "Co-occurrence",
                    })
                return recommendations

            # TẦNG 2: Fallback TF-IDF (tương đồng tên/mô tả sản phẩm)
            query_tfidf = """
                SELECT Similar_StockCode AS stock_code, Similarity_Score AS score
                FROM recommender_tfidf_similarity
                WHERE StockCode = ?
                ORDER BY Similarity_Score DESC
                LIMIT ?
            """
            df_tfidf = pd.read_sql_query(query_tfidf, conn, params=(stock_code, top_k))
            if not df_tfidf.empty:
                for _, row in df_tfidf.iterrows():
                    recommendations.append({
                        "stock_code": str(row['stock_code']),
                        "score": float(row['score']),
                        "strategy": "TF-IDF Content-Based",
                    })
                return recommendations

            # TẦNG 3: Fallback sản phẩm phổ biến nhất
            # (phổ biến = tổng số lần được mua kèm, tính từ bảng co-occurrence)
            query_pop = """
                SELECT StockCode_A AS stock_code, SUM(Co_Occurrence_Count) AS total_freq
                FROM recommender_co_occurrence
                GROUP BY StockCode_A
                ORDER BY total_freq DESC
                LIMIT ?
            """
            df_pop = pd.read_sql_query(query_pop, conn, params=(top_k,))
            for _, row in df_pop.iterrows():
                recommendations.append({
                    "stock_code": str(row['stock_code']),
                    "score": float(row['total_freq']),
                    "strategy": "Popular_Fallback",
                })
            return recommendations

    # ------------------------------------------------------------------ #
    # RFM CLUSTERING (nearest-centroid, giống cách K-Means gán cụm)
    # ------------------------------------------------------------------ #
    def _build_rfm_model(self):
        """Dựng lại bộ chuẩn hóa, tâm cụm và tên nhóm từ bảng rfm_kmeans_clusters."""
        with closing(self._get_db_connection()) as conn:
            df = pd.read_sql_query(
                "SELECT Recency, Frequency, Monetary, Cluster_KMeans FROM rfm_kmeans_clusters",
                conn,
            )

        cols = ['Recency', 'Frequency', 'Monetary']
        X_log = np.log1p(df[cols].astype(float))

        # Cùng phép chuẩn hóa với bước huấn luyện (log1p -> StandardScaler, std tổng thể ddof=0)
        mu = X_log.mean()
        sigma = X_log.std(ddof=0).replace(0, 1.0)
        X_scaled = (X_log - mu) / sigma

        # Tâm cụm trong không gian đã chuẩn hóa = tâm mà K-Means dùng để gán cụm
        centroids = X_scaled.groupby(df['Cluster_KMeans']).mean()

        # Đặt tên theo đặc điểm của cụm, không theo số thứ tự cụm
        # (số cụm của K-Means là tùy ý, mỗi lần huấn luyện có thể khác nhau).
        # Điểm giá trị: mua nhiều, chi nhiều, mua gần đây -> điểm cao.
        value_score = centroids['Frequency'] + centroids['Monetary'] - centroids['Recency']
        ranked = value_score.sort_values(ascending=False).index.tolist()

        names = {cluster: NAME_REGULAR for cluster in ranked}
        names[ranked[0]] = NAME_HIGH_VALUE
        if len(ranked) > 1:
            names[ranked[-1]] = NAME_AT_RISK

        return {"mu": mu, "sigma": sigma, "centroids": centroids, "names": names}

    def predict_rfm_cluster(self, recency: float, frequency: float, monetary: float):
        if self._rfm_model is None:
            self._rfm_model = self._build_rfm_model()
        model = self._rfm_model

        point = np.log1p(pd.Series(
            {'Recency': recency, 'Frequency': frequency, 'Monetary': monetary}, dtype=float
        ))
        point_scaled = (point - model["mu"]) / model["sigma"]

        # Khoảng cách Euclidean đến từng tâm cụm
        distances = {
            cluster: float(np.linalg.norm(point_scaled.values - centroid.values))
            for cluster, centroid in model["centroids"].iterrows()
        }
        best_cluster = int(min(distances, key=distances.get))

        return {
            "cluster_label": best_cluster,
            "cluster_name": model["names"].get(best_cluster, f"Cluster {best_cluster}"),
        }