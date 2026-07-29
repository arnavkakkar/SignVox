# SignVox

Real-time **Indian Sign Language (ISL)** gesture recognition: webcam →
hand landmarks → ML model → text + speech, in the browser.

The system is built around one design principle: **the ML model only
ever consumes a flat feature vector.** Today that vector comes from
MediaPipe Hands running on webcam video. Tomorrow it can come from a
sensor glove instead — the model, the API, and the frontend
prediction flow don't need to change.

```text
Webcam → MediaPipe Hands → 21 landmarks → 63-value feature vector → ML model → gesture + confidence → Text + Speech
```

## Project Structure

```text
SignVox/
├── frontend/           React + Vite + TypeScript + Tailwind
│   ├── src/
│   │   ├── components/ WebcamFeed, PredictionDisplay, PredictionHistory, StatusIndicator
│   │   ├── pages/      Home, Recognition
│   │   ├── services/   api.ts (Axios client)
│   │   ├── hooks/      useHandLandmarks, useSpeech
│   │   └── utils/      featureVector.ts
│   └── ...
├── backend/            FastAPI + OpenCV + MediaPipe + scikit-learn
│   ├── app/
│   │   ├── api/        routes.py
│   │   ├── ml/         model.py, preprocessing.py
│   │   ├── services/   prediction_service.py
│   │   ├── models/     schemas.py
│   │   └── utils/      logger.py, exceptions.py
│   ├── data/           landmarks.csv (your collected dataset)
│   ├── saved_models/   gesture_model.joblib (trained model)
│   └── scripts/        collect_data.py, train_model.py
└── README.md
```

## Getting Started

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

The API will be live at `http://localhost:8000`. Visit `/docs` for the
interactive Swagger UI.

### 2. Collect a dataset

```bash
cd backend
python scripts/collect_data.py --label Hello --output data/landmarks.csv
```

- Press **SPACE** to save the current frame's landmarks under the active label.
- Press **n** to change the label.
- Press **q** to quit.

Repeat for every gesture you want the model to recognize. Aim for at
least 50–100 samples per gesture, varying hand position/angle slightly.

### 3. Train the model

```bash
cd backend
python scripts/train_model.py --dataset data/landmarks.csv
```

This trains Random Forest, SVM, and KNN classifiers, compares them on
accuracy/precision/recall/F1, prints a confusion matrix, and saves the
best-performing model to `saved_models/gesture_model.joblib`.

You can also trigger training via the API:

```bash
curl -X POST http://localhost:8000/train -H "Content-Type: application/json" -d '{}'
```

### 4. Frontend

```bash
cd frontend
npm install
cp .env.example .env   # adjust VITE_API_BASE_URL if needed
npm run dev
```

Visit `http://localhost:5173`, click **Start Recognition**, allow
camera access, and start signing.

## API Reference

| Method | Path          | Description                              |
|--------|---------------|-------------------------------------------|
| GET    | `/`           | Health check                              |
| POST   | `/predict`    | `{ features: number[63] }` → gesture + confidence |
| POST   | `/train`      | Train/retrain the classifier from a CSV   |
| POST   | `/save-model` | Persist the current model to disk         |
| POST   | `/load-model` | Load a previously saved model             |

## Notes on the "swap the glove in later" design

- The **feature vector is the contract**: 63 floats (21 landmarks × x,y,z).
- `app/ml/model.py` and `app/ml/preprocessing.py` never import OpenCV
  or MediaPipe — they only work with numpy arrays.
- On the frontend, `utils/featureVector.ts` is the single place that
  knows how to turn "landmarks" into the flat vector the API expects.
  A future glove integration would add a new hook (e.g.
  `useGloveSensors.ts`) that produces the same shape of array and
  feeds it into the exact same `predictGesture()` call.

## Future Scope

- Smart glove integration (sensor values → same feature vector contract)
- Dynamic/continuous gesture recognition (temporal models)
- Full sentence recognition
- LSTM/GRU sequence models
- Mobile application
- Multi-language speech output

## License

MIT — see [LICENSE](./LICENSE).
