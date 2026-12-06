# Financial Disclosure & Corporate Risk Intelligence

An NLP multiclass text-classification project that predicts a risk category
from a corporate risk disclosure.

## Dataset
PenumbraAI/sec-edgar-filing-risks:
https://huggingface.co/datasets/PenumbraAI/sec-edgar-filing-risks

## Input and target
- Input: `risk_text`
- Target: `risk_category`

## Models
- Multinomial Naive Bayes
- Logistic Regression

## Text representation
TF-IDF

## Run locally
1. Install Python.
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure `best_model_pipeline.joblib` is in this folder.
4. Run: `streamlit run app.py`

## Important limitations
Dataset labels are automatically assigned and not human-verified.
The dataset is based on US SEC filings, not Pakistani PSX filings.
Predictions classify disclosure text and do not establish actual risk,
legal compliance, fraud, or future financial loss.
