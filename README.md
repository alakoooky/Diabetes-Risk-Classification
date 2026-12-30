# Diabetes Risk Classification App

An educational machine learning project that takes a diabetes classification model from notebook experimentation to a small Streamlit application.

The project demonstrates data preparation, a scikit-learn preprocessing/model pipeline, model persistence with Joblib, and inference through a separate Python module.

> **Disclaimer:** This is a learning/demo project built with a sample dataset. It is not a medical device, diagnostic system, or substitute for professional medical advice. Predictions must not be used to make healthcare decisions.

## Project workflow

1. Explore the diabetes dataset in Jupyter notebooks.
2. Split the data into training and test sets.
3. Train a pipeline using `StandardScaler` and `LogisticRegression`.
4. Save the fitted pipeline with Joblib.
5. Load the saved pipeline in the prediction module.
6. Enter sample feature values in the Streamlit interface to view the model output.

## Tech stack

- Python
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- python-dotenv

## Repository structure

```text
.
├── .devcontainer/          # GitHub Codespaces / VS Code container setup
├── notebook/               # Model training and model-loading experiments
├── model_dir/              # Saved trained pipeline
├── app.py                  # Streamlit user interface
├── predictor.py            # Loads model and performs inference
├── training.py             # Trains and saves the ML pipeline
├── diabetes.csv            # Sample dataset
├── .env.example            # Example local configuration
├── requirements.txt        # Python dependencies
└── README.md
```

Runtime logs and local environment files are generated locally and are intentionally not tracked.

## Run locally

### 1. Clone and enter the project

```bash
git clone https://github.com/alakoooky/Diabetes-Risk-Classification.git
cd Diabetes-Risk-Classification
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

Activate it:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Then install:

```bash
pip install -r requirements.txt
```

### 3. Configure the project

Copy `.env.example` to `.env` and adjust values only if needed. The default configuration uses paths relative to the project directory.

### 4. Train the model (optional)

```bash
python training.py
```

This creates the model file under `model_dir/`.

### 5. Launch the application

```bash
streamlit run app.py
```

The application expects the trained model at `model_dir/diabetes_pipeline_trained.joblib`. If it is not present, run the training script first.

## Notebooks

- `save_trained_model.ipynb`: experiments with training a pipeline and saving it.
- `load_trained_model.ipynb`: demonstrates loading a saved model and generating predictions.

The notebooks are retained as learning material; the Python scripts provide the application workflow.

## Important notes

- Use the same compatible scikit-learn environment when saving and loading a Joblib model.
- The sample dataset and model are included for reproducibility of this learning demo.
- Model performance on a sample dataset does not establish clinical validity.
