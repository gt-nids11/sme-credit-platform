from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import redis
import os
import json
import logging

# Set up logging for the API layer
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Core App setup
app = FastAPI(
    title="SME Credit Assessment API",
    description="Backend API layering data collection, ML processing, graph evaluation, and Blockchain connections.",
    version="1.0.0"
)

# CORS structure for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Step 1: OAuth2 Security Scheme
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Setup infra connections via ENV Vars
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://user:pass@localhost/db")

# Simple Redis initialization (lazy loading)
redis_client = None

@app.on_event("startup")
async def startup_event():
    global redis_client
    try:
        redis_client = redis.from_url(REDIS_URL, decode_responses=True)
        # Check connection
        redis_client.ping()
        logger.info("Connected to Redis successfully.")
    except Exception as e:
        logger.warning(f"Failed to connect to Redis: {e}")

def get_current_user(token: str = Depends(oauth2_scheme)):
    # Mock token verification for the prototype
    if not token or token != "mock_trusted_token":
         raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"user_id": 1, "role": "admin"}


# Schemas
class SMERequest(BaseModel):
    business_id: str
    monthly_revenues: list[float]
    txn_count: int
    avg_payment_delay_days: float
    gst_filed: bool
    supplier_payments_ontime_pct: float

# Routes
@app.post("/api/v1/auth/token")
async def generate_token():
    # Returns a mock token representing OAuth flow
    return {"access_token": "mock_trusted_token", "token_type": "bearer"}

@app.post("/api/v1/sme/assess")
async def assess_sme_credit(data: SMERequest, current_user: dict = Depends(get_current_user)):
    """
    Step 1: Ingest Data via REST.
    Step 2: Pushes Data to Feature Engineering layers (Pandas / NumPy).
    Step 3: Fetches ML Assessment models (XGBoost, TF, SHAP).
    Step 4: Computes clustering and Neo4j graph proximity.
    Step 5: Invokes Smart Contract (Hyperledger/Solidity context).
    """
    try:
        # Cache Check (Infra Layer: Redis)
        if redis_client:
            cached_score = redis_client.get(f"sme_score:{data.business_id}")
            if cached_score:
                return json.loads(cached_score)
        
        # NOTE: MOCK IMPL FOR STRUCTURAL VALIDATION.
        # Calling feature engineering logic...
        # Importing processing script inside core
        from ml.pipeline import run_end_to_end_assessment
        
        assessment_result = run_end_to_end_assessment(data.dict())
        
        # Store in Redis layer for fast retrieval
        if redis_client:
            redis_client.setex(
                f"sme_score:{data.business_id}", 
                3600, # 1 hr cache
                json.dumps(assessment_result)
            )
            
        return assessment_result

    except Exception as e:
        logger.error(f"Error processing assessment: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal assessment pipeline failure")

@app.get("/api/v1/health")
async def health_check():
    return {"status": "ok", "db": "configured", "redis": "configured", "neo4j": "configured"}
