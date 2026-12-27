from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import os
from dotenv import load_dotenv

from app.analyzer import analyze_market
from app.ml_engine import MLEngine
from app.openai_helper import get_openai_insight

load_dotenv()

app = FastAPI(
    title="Hybrid SMC AI Server",
    version="2.0.0",
    description="Advanced local + OpenAI hybrid analysis server for MT5 EA"
)

API_KEY = os.getenv("API_KEY", "$B$Wakhungu32$8$")
ml_engine = MLEngine()

# -------------------- Models --------------------
class Candle(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: int = 0

class Position(BaseModel):
    ticket: int
    type: str
    volume: float
    price_open: float
    sl: float
    tp: float
    profit: float

class Indicators(BaseModel):
    ema20: float
    ema50: float
    rsi14: float
    macd: float
    macd_signal: float
    atr14: float

class EASignal(BaseModel):
    direction: str
    bull_score: int
    bear_score: int

class AnalyzeRequest(BaseModel):
    symbol: str
    timeframe: str
    digits: int
    point: float
    bid: float
    ask: float
    spread_points: int
    account_balance: float
    account_equity: float
    open_positions: int
    indicators: Indicators
    ea_signal: EASignal
    positions: List[Position] = []
    pending_orders: List[Any] = []
    candles: List[Candle]

class AnalyzeResponse(BaseModel):
    direction: str
    confidence: float
    opposite_confidence: float = 0.0
    allow_trade: bool
    sl: float = 0.0
    tp: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    regime: str = "unknown"
    reason: str = ""
    ml_score: float = 0.0
    openai_used: bool = False

# -------------------- Auth --------------------
def verify_api_key(x_api_key: Optional[str] = Header(None),
                   authorization: Optional[str] = Header(None)):
    key = None
    if x_api_key:
        key = x_api_key
    elif authorization and authorization.startswith("Bearer "):
        key = authorization[7:]
    
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return True

# -------------------- Endpoints --------------------
@app.get("/")
def root():
    return {
        "service": "Hybrid SMC AI Server",
        "version": "2.0.0",
        "status": "online",
        "endpoints": ["/api/analyze", "/api/health", "/api/feedback"]
    }

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "ml_enabled": os.getenv("ML_ENABLED", "true").lower() == "true",
        "openai_configured": bool(os.getenv("OPENAI_API_KEY"))
    }

@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest, _: bool = Depends(verify_api_key)):
    # 1. Local analysis
    local = analyze_market(req)

    # 2. ML calibration
    ml_score = ml_engine.predict(req, local)

    # 3. Optional OpenAI
    openai_insight = None
    openai_used = False
    if os.getenv("OPENAI_API_KEY"):
        openai_insight = await get_openai_insight(req, local)
        if openai_insight:
            openai_used = True

    # 4. Fusion
    direction = local["direction"]
    confidence = local["confidence"]
    opposite = local["opposite_confidence"]

    if ml_score is not None:
        confidence = (confidence * 0.7) + (ml_score * 0.3)

    if openai_insight:
        if openai_insight.get("direction") in ["BUY", "SELL"]:
            direction = openai_insight["direction"]
        if "confidence" in openai_insight:
            confidence = (confidence * 0.6) + (openai_insight["confidence"] * 0.4)
        if "reason" in openai_insight:
            local["reason"] = openai_insight["reason"]

    confidence = max(0.0, min(1.0, confidence))
    opposite = max(0.0, min(1.0, opposite))

    allow = direction in ["BUY", "SELL"] and confidence >= 0.53

    return AnalyzeResponse(
        direction=direction,
        confidence=round(confidence, 4),
        opposite_confidence=round(opposite, 4),
        allow_trade=allow,
        sl=local.get("sl", 0.0),
        tp=local.get("tp", 0.0),
        stop_loss=local.get("sl", 0.0),
        take_profit=local.get("tp", 0.0),
        regime=local.get("regime", "unknown"),
        reason=local.get("reason", ""),
        ml_score=round(ml_score or 0.0, 4),
        openai_used=openai_used
    )

@app.post("/api/feedback")
async def feedback(data: Dict[str, Any], _: bool = Depends(verify_api_key)):
    ml_engine.record_outcome(data)
    return {"status": "recorded", "samples": ml_engine.sample_count()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=os.getenv("HOST", "0.0.0.0"),
                port=int(os.getenv("PORT", 8001)), reload=False)
