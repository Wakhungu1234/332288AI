import os
from typing import Optional, Dict, Any
from openai import AsyncOpenAI

client = None
if os.getenv("OPENAI_API_KEY"):
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def get_openai_insight(req, local) -> Optional[Dict[str, Any]]:
    if client is None:
        return None

    prompt = f"""
You are an expert SMC / ICT price action trader.
Symbol: {req.symbol} | Timeframe: {req.timeframe}
Current bid/ask: {req.bid}/{req.ask}
EMA20: {req.indicators.ema20} | EMA50: {req.indicators.ema50}
RSI: {req.indicators.rsi14} | ATR: {req.indicators.atr14}
Local analysis: direction={local['direction']}, confidence={local['confidence']}, regime={local['regime']}
EA scores: Bull={req.ea_signal.bull_score} Bear={req.ea_signal.bear_score}

Give a short trading decision in this exact JSON format only:
{{"direction": "BUY" or "SELL" or "WAIT", "confidence": 0.0-1.0, "reason": "one sentence"}}
"""

    try:
        response = await client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=150
        )
        text = response.choices[0].message.content.strip()
        import json
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
    except Exception as e:
        print("OpenAI error:", e)
    return None
