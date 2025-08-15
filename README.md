# CrowdShield AI - ML Microservice (Python)

This repository contains a production-ready **ML microservice** for CrowdShield AI that provides two REST endpoints used by the backend:
- `POST /insights` — compute a **risk score** and recommendation for a given event based on recent pings and zone statistics.
- `POST /predictions` — forecast short-term (configurable horizon) risk predictions per zone.

This service is written in **Python (FastAPI)** and includes:
- training scripts that generate lightweight, deterministic models using synthetic data (so the service runs offline without large downloads)
- a simple but extensible ML feature pipeline
- model serialization (joblib)
- validation & typed schemas (Pydantic)
- unit tests and developer guide
- Dockerfile for containerization

> The models in `models/` are **toy but realistic**: they illustrate how real features are engineered and consumed. Replace them with your own production-trained models when available.

---

## Quick start (local)

```bash
cd crowdshield-ml-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# train baseline models (creates models/*.joblib)
python src/train/train_models.py
# run service
uvicorn src.app:app --host 0.0.0.0 --port 5001 --reload
# health: http://localhost:5001/health
```

## Endpoints

### POST /insights
Request JSON schema:
```
{
  "eventId": "string",
  "recentPings": [{"lat": number, "lng": number, "ts": "ISO8601"}],
  "zoneStats": [{"zoneId":"string", "density": number, "flow": number}]
}
```
Response JSON:
```
{
  "riskScore": number,          # 0..1
  "recommendation": "string",
  "confidence": number,         # 0..1
  "factors": [{"name":"string","weight":number}]
}
```

### POST /predictions
Request JSON schema:
```
{
  "eventId": "string",
  "horizonMinutes": 5,
  "features": {...}  # optional extra features
}
```
Response JSON:
```
{
  "horizonMinutes": 5,
  "predictions": [{"zoneId":"string","risk":number,"confidence":number}],
  "generatedAt": "ISO8601"
}
```

---

## Integration with backend (Node.js)

- Set `ML_BASE` in backend `.env` to `http://localhost:5001` (or the container host).
- Backend calls:
  - `POST ${ML_BASE}/insights` with `{ eventId, recentPings, zoneStats }`
  - `POST ${ML_BASE}/predictions` with `{ eventId, horizonMinutes, features }`
- If ML is slow/unavailable, backend should implement a timeout (e.g., 1.5s) and fallback to cached insights or degraded response. Example backend pseudo-call using axios is provided in the main repo.

---

## Developer guide (ML engineer)

See `docs/DEVELOPER_GUIDE.md` in this repo for a detailed walkthrough of the feature pipeline, model training, replacing models, running tests, and deploying the microservice.

---
