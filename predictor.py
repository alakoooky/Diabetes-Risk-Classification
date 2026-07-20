import pandas as pd
from joblib import load
import logging


MODEL_PATH = "/Users/alakooky/Downloads/Programming/Data Analysis/Python/NOTEBOOK_TO_SCRIPT/model_dir/diabetes_pipeline_trained.joblib"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("/Users/alakooky/Downloads/Programming/Data Analysis/Python/NOTEBOOK_TO_SCRIPT/log/app.log")
    ]
)

logging.info("Loading training model...")
model = load(MODEL_PATH)
logging.info("Training model loaded")


def predict(input_data : dict):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    logging.info("Model provided a prediction")
    return prediction

     
# new_data = {
#     "Pregnancies": 2,
#     "Glucose": 120,
#     "BloodPressure": 70,
#     "SkinThickness": 25,
#     "Insulin": 80,
#     "BMI": 28.5,
#     "DiabetesPedigreeFunction": 0.45,
#     "Age": 35
# }
        
# print(predict(new_data))