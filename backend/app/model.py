import os
import json
from typing import Dict, Any, List, Optional
import joblib
import numpy as np

class ModelNotReadyError(RuntimeError):
    pass

class RansomwareModel:
    """
    Loads a trained sklearn model (saved by train.py) and serves predictions.
    Saved artifact is a dict:
        {
          "model": <sklearn estimator>,
          "feature_names": [..],
          "label_col": "Benign",
          "id_cols": ["FileName", "md5Hash"]
        }
    """
    def __init__(self, artifact_path: str):
        self.artifact_path = artifact_path
        self._bundle: Optional[Dict[str, Any]] = None

        # fallback expected features if model isn't trained yet
        self._fallback_features = [
            "Machine","DebugSize","DebugRVA","MajorImageVersion","MajorOSVersion",
            "ExportRVA","ExportSize","IatVRA","MajorLinkerVersion","MinorLinkerVersion",
            "NumberOfSections","SizeOfStackReserve","DllCharacteristics","ResourceSize","BitcoinAddresses"
        ]

        self._try_load()

    def _try_load(self) -> None:
        if os.path.exists(self.artifact_path):
            self._bundle = joblib.load(self.artifact_path)
        else:
            self._bundle = None

    def reload(self) -> None:
        self._try_load()

    def is_loaded(self) -> bool:
        return self._bundle is not None

    def expected_features_fallback(self) -> List[str]:
        # Use trained model features if available; otherwise fallback list
        if self._bundle and "feature_names" in self._bundle:
            return list(self._bundle["feature_names"])
        return list(self._fallback_features)

    def get_feature_names(self) -> List[str]:
        if not self._bundle:
            raise ModelNotReadyError("Model not loaded.")
        return list(self._bundle["feature_names"])

    def info(self) -> Dict[str, Any]:
        if not self._bundle:
            raise ModelNotReadyError("Model not loaded.")
        m = self._bundle["model"]
        return {
            "artifact_path": self.artifact_path,
            "model_type": type(m).__name__,
            "n_features": len(self._bundle["feature_names"]),
            "label_col": self._bundle.get("label_col", "Benign"),
            "id_cols": self._bundle.get("id_cols", []),
        }

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        if not self._bundle:
            raise ModelNotReadyError("Model not loaded.")

        feature_names = list(self._bundle["feature_names"])
        missing = [f for f in feature_names if f not in features]
        extra = [k for k in features.keys() if k not in feature_names]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        if extra:
            # not fatal, but helps user
            raise ValueError(f"Unknown/extra features (remove these): {extra}")

        x = np.array([[float(features[f]) for f in feature_names]], dtype=float)
        clf = self._bundle["model"]

        # predict_proba order is by clf.classes_
        proba = clf.predict_proba(x)[0]
        classes = list(clf.classes_)  # e.g., [0,1] or [1,0]
        proba_map = {int(c): float(p) for c, p in zip(classes, proba)}

        benign_p = proba_map.get(1, 0.0)
        malicious_p = proba_map.get(0, 0.0)
        pred_label = int(clf.predict(x)[0])

        return {
            "predicted_label": pred_label,     # 1 => benign, 0 => malicious (ransomware-like)
            "benign_probability": benign_p,
            "malicious_probability": malicious_p,
            "used_features": {f: float(features[f]) for f in feature_names},
        }
