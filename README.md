# Ransomware Web App (Dataset-driven)

This project turns your dataset into a simple **end-to-end website**:

- **Backend (FastAPI)** loads a trained ML model and exposes `/predict`
- **Frontend (HTML + JS)** takes input features and shows the prediction + mitigation advice

## 1) Setup backend

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2) Train the model (from your dataset)

```bash
python train.py
```

It will create:

- `backend/artifacts/model.joblib`

## 3) Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

Test in browser:

- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs (Swagger)

## 4) Run the frontend

### Option A: Open directly
Open `frontend/index.html` in a browser.

### Option B: Serve via a simple local server
```bash
cd frontend
python -m http.server 5173
```
Then open: http://127.0.0.1:5173

## Notes about labels

Your dataset has a column:

- `Benign` (1 = benign, 0 = malicious)

So in this demo:
- **Benign=0** is treated as **"Malicious (Ransomware-like)"**.
If you have a dedicated ransomware label column in a different dataset, change `LABEL_COL` in `train.py`.

## Features used (from your CSV)

We drop identifiers (`FileName`, `md5Hash`) and train on numeric features:

Machine, DebugSize, DebugRVA, MajorImageVersion, MajorOSVersion, ExportRVA, ExportSize, IatVRA, MajorLinkerVersion, MinorLinkerVersion, NumberOfSections, SizeOfStackReserve, DllCharacteristics, ResourceSize, BitcoinAddresses
