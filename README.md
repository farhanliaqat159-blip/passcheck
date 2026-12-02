# Passcheck

Live password-strength checker: Flask API + single-page frontend around your `model.pkl`
(RandomForest, 150 trees; features: uppercase, lowercase, digits, special_characters, length).

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py                                        # http://127.0.0.1:5000

Production: `gunicorn -w 2 -b 0.0.0.0:8000 app:app` behind HTTPS.

## API
- `POST /api/predict`  `{"features": {"uppercase":1,"lowercase":8,"digits":2,"special_characters":1,"length":12}}`
  -> `{label, level, score, confidence, probabilities}`
- `GET /api/model`  model metadata + feature importances
- `GET /api/health`

The browser counts characters locally and sends only the counts. The password never reaches the server.
Class mapping (0 weak, 1 medium, 2 strong) is inferred from model behaviour; edit `LABELS` in `app.py` if yours differs.
