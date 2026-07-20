import os
import logging
from dotenv import load_dotenv
from joblib import dump
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

load_dotenv()

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT"))
DATASET_NAME = os.getenv("DATASET_NAME")

MODEL_NAME = os.getenv("MODEL_NAME")

LOG_DIR = Path(PROJECT_ROOT / os.getenv("LOG_DIR"))
LOG_DIR.mkdir(exist_ok=True)

LOG_NAME = LOG_DIR / os.getenv("LOG_NAME")

TARGET_COL = os.getenv("TARGET_COL")
TEST_SIZE = float(os.getenv("TEST_SIZE"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_NAME)
    ]
)

def training_model():    
    
    try:            
        logging.info("Training Execution Started")
        logging.info("Loading dataset...")
        df = pd.read_csv(DATASET_NAME)
        logging.info("Dataset loaded successfully")


        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]


        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )


        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced"))
            ]
        )

        #model training
        logging.info("Model Training Started")
        pipeline.fit(X_train, y_train)
        logging.info("Model Training Succesfully completed")

        #checking 
        train_acc = accuracy_score(y_train, pipeline.predict(X_train))
        test_acc = accuracy_score(y_test, pipeline.predict(X_test))


        train_report = classification_report(y_train, pipeline.predict(X_train))
        test_report = classification_report(y_test, pipeline.predict(X_test))

        print(train_report)
        print(test_report)

        logging.info("Model Trained and Accuracy generated")
        dump(pipeline, MODEL_NAME)
    
    except Exception as e:
        print("Training Failed due to : ", e)    
        logging.exception("Training Failed due to : ", e)
        raise
    
if __name__ == "__main__":
    training_model()