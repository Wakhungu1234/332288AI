import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from sklearn.linear_model import LogisticRegression
import joblib

class MLEngine:
    def __init__(self):
        self.enabled = os.getenv("ML_ENABLED", "true").lower() == "true"
        self.min_samples = int(os.getenv("ML_MIN_SAMPLES", 30))
        self.data_file = Path("ml_data.json")
        self.model_file = Path("ml_model.joblib")
        self.records = []
        self.model = None
        self._load()

    def _load(self):
        if self.data_file.exists():
            try:
                self.records = json.loads(self.data_file.read_text())
            except:
                self.records = []
        if self.model_file.exists():
            try:
                self.model = joblib.load(self.model_file)
            except:
                self.model = None

    def _save(self):
        self.data_file.write_text(json.dumps(self.records[-2000:]))
        if self.model:
            joblib.dump(self.model, self.model_file)

    def sample_count(self):
        return len(self.records)

    def record_outcome(self, data: Dict[str, Any]):
        if not self.enabled:
            return
        self.records.append({
            "direction": data.get("direction"),
            "confidence": float(data.get("confidence", 0.5)),
            "win": bool(data.get("win", False)),
            "profit": float(data.get("profit", 0)),
            "symbol": data.get("symbol", "")
        })
        self._save()
        if len(self.records) >= self.min_samples:
            self._train()

    def _train(self):
        if len(self.records) < self.min_samples:
            return
        X = np.array([[r["confidence"]] for r in self.records])
        y = np.array([1 if r["win"] else 0 for r in self.records])
        self.model = LogisticRegression()
        self.model.fit(X, y)
        self._save()

    def predict(self, req, local_result) -> Optional[float]:
        if not self.enabled or self.model is None:
            return None
        conf = local_result.get("confidence", 0.5)
        try:
            proba = self.model.predict_proba([[conf]])[0][1]
            return float(proba)
        except:
            return None
