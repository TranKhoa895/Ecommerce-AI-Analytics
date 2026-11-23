from fastapi import FastAPI, HTTPException
from app.schemas import RecommenderRequest, RecommenderResponse, RFMRequest, RFMResponse
from app.services import InferenceService

app = FastAPI(
    title="E-commerce Real-time Serving API",
    description="Hệ thống API theo thời gian thực phục vụ nhu cầu gợi ý sản phẩm (Recommender) và phân cụm nhóm khách hàng (RFM)",
    version="1.0.0"
)

inference_service = InferenceService()

@app.get("/health", tags=["Health Check"])
def health_check():
    return {"status": "healthy", "service": "E-commerce Fast API Service"}

@app.post("/api/v1/recommend", response_model=RecommenderResponse, tags=["Recommender Engine"])
def recommend_products(payload: RecommenderRequest):
    try:
        results = inference_service.recommend_items(
            stock_code=payload.stock_code,
            top_k=payload.top_k
        )
        return {
            "input_stock_code": payload.stock_code, 
            "recommendations": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi Inference Recommender: {str(e)}")

@app.post("/api/v1/segment-customer", response_model=RFMResponse)
def segment_customer(payload: RFMRequest):
    try:
        result = inference_service.predict_rfm_cluster(
            payload.recency, payload.frequency, payload.monetary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi Inference RFM: {str(e)}")
    return {
        "recency": payload.recency,
        "frequency": payload.frequency,
        "monetary": payload.monetary,
        **result,
    }
    