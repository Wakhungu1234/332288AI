from typing import Dict, Any
import numpy as np

def analyze_market(req) -> Dict[str, Any]:
    candles = req.candles
    ind = req.indicators
    ea = req.ea_signal

    if len(candles) < 20:
        return {
            "direction": "WAIT",
            "confidence": 0.0,
            "opposite_confidence": 0.0,
            "sl": 0.0,
            "tp": 0.0,
            "regime": "insufficient_data",
            "reason": "Not enough candles"
        }

    closes = np.array([c.close for c in candles])
    highs  = np.array([c.high for c in candles])
    lows   = np.array([c.low for c in candles])

    atr = ind.atr14
    recent_range = highs[-10:].max() - lows[-10:].min()
    volatility = recent_range / atr if atr > 0 else 1.0

    ema_diff = ind.ema20 - ind.ema50
    trend_strength = abs(ema_diff) / atr if atr > 0 else 0

    if trend_strength > 1.5 and volatility < 2.0:
        regime = "trending"
    elif volatility > 2.5:
        regime = "volatile"
    else:
        regime = "ranging"

    direction = "WAIT"
    conf = 0.45
    opposite = 0.30

    bull_score = ea.bull_score
    bear_score = ea.bear_score

    if ind.rsi14 < 35 and ind.ema20 > ind.ema50:
        bull_score += 15
    if ind.rsi14 > 65 and ind.ema20 < ind.ema50:
        bear_score += 15

    if ind.macd > ind.macd_signal:
        bull_score += 8
    else:
        bear_score += 8

    if bull_score > bear_score + 8:
        direction = "BUY"
        conf = min(0.92, 0.52 + (bull_score - bear_score) / 120)
        opposite = max(0.15, 0.55 - conf)
    elif bear_score > bull_score + 8:
        direction = "SELL"
        conf = min(0.92, 0.52 + (bear_score - bull_score) / 120)
        opposite = max(0.15, 0.55 - conf)

    if regime == "trending":
        conf = min(0.95, conf + 0.07)
    elif regime == "ranging":
        conf *= 0.85

    atr_mult_sl = 1.6
    atr_mult_tp = 2.6
    mid = (req.bid + req.ask) / 2

    if direction == "BUY":
        sl = mid - atr * atr_mult_sl
        tp = mid + atr * atr_mult_tp
    elif direction == "SELL":
        sl = mid + atr * atr_mult_sl
        tp = mid - atr * atr_mult_tp
    else:
        sl = tp = 0.0

    reason = f"Regime={regime} | Bull={bull_score} Bear={bear_score} | RSI={ind.rsi14:.1f}"

    return {
        "direction": direction,
        "confidence": round(conf, 4),
        "opposite_confidence": round(opposite, 4),
        "sl": round(sl, req.digits),
        "tp": round(tp, req.digits),
        "regime": regime,
        "reason": reason
    }
