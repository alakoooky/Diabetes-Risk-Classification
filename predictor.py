from pathlib import Path
import logging

import pandas as pd
from joblib import load

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_dir" / "diabetes_pipeline_trained.joblib"
LOG_DIR = BASE_DIR / "log"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
    ],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run 'python training.py' first."
    )

logging.info("Loading trained model")
model = load(MODEL_PATH)
logging.info("Trained model loaded")


def predict(input_data: dict):
    """Return the model's predicted class for one input record."""
    features = pd.DataFrame([input_data])
    prediction = model.predict(features)[0]
    logging.info("Prediction generated")
    return prediction
