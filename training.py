import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATASET_PATH = BASE_DIR / os.getenv("DATASET_NAME", "diabetes.csv")
TARGET_COL = os.getenv("TARGET_COL", "Outcome")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
MODEL_DIR = BASE_DIR / os.getenv("MODEL_DIR", "model_dir")
MODEL_NAME = os.getenv("MODEL_NAME", "diabetes_pipeline_trained.joblib")
LOG_DIR = BASE_DIR / os.getenv("LOG_DIR", "log")
LOG_NAME = os.getenv("LOG_NAME", "training.log")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / LOG_NAME, encoding="utf-8"),
    ],
)


def training_model():
    """Train, evaluate, and persist the diabetes classification pipeline."""
    try:
        logging.info("Starting model training")
        if not DATASET_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

        df = pd.read_csv(DATASET_PATH)
        if TARGET_COL not in df.columns:
            raise ValueError(f"Target column '{TARGET_COL}' not found in dataset")

        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)
        test_predictions = pipeline.predict(X_test)

        print(f"Training accuracy: {accuracy_score(y_train, train_predictions):.3f}")
        print(f"Test accuracy: {accuracy_score(y_test, test_predictions):.3f}")
        print("\nTest classification report:")
        print(classification_report(y_test, test_predictions))

        model_path = MODEL_DIR / MODEL_NAME
        dump(pipeline, model_path)
        logging.info("Saved trained pipeline to %s", model_path)
        return pipeline

    except Exception:
        logging.exception("Model training failed")
        raise


if __name__ == "__main__":
    training_model()
