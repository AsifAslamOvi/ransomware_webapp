import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

BACKEND_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BACKEND_ROOT, "data", "data_file.csv")
ARTIFACT_DIR = os.path.join(BACKEND_ROOT, "artifacts")
ARTIFACT_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")

ID_COLS = ["FileName", "md5Hash"]
LABEL_COL = "Benign"

def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    feature_cols = [c for c in df.columns if c not in ID_COLS + [LABEL_COL]]
    X = df[feature_cols]
    y = df[LABEL_COL].astype(int)

    # Stratified split because classes might be imbalanced
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # A solid baseline for tabular features
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        max_depth=None
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, list(clf.classes_).index(1)]  # prob of benign=1

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", pos_label=1)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = None

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])  # rows=true, cols=pred

    metrics = {
        "accuracy": float(acc),
        "precision_benign(1)": float(prec),
        "recall_benign(1)": float(rec),
        "f1_benign(1)": float(f1),
        "roc_auc_benign(1)": (float(auc) if auc is not None else None),
        "confusion_matrix_labels_[0,1]": cm.tolist(),
        "note": "Benign=1 means benign. Benign=0 means malicious (ransomware-like).",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": feature_cols,
    }

    bundle = {
        "model": clf,
        "feature_names": feature_cols,
        "label_col": LABEL_COL,
        "id_cols": ID_COLS,
        "metrics": metrics,
    }

    joblib.dump(bundle, ARTIFACT_PATH)

    print("✅ Training complete")
    print(f"Saved model -> {ARTIFACT_PATH}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
