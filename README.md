# 📊 Multiclass Corporate Risk Classification from SEC Financial Disclosures using NLP

An end-to-end Natural Language Processing (NLP) and Machine Learning web application that predicts the **risk category** of a corporate risk disclosure across **14 distinct categories**, including **Financial**, **Legal**, **Cybersecurity**, **Regulatory**, **Supply Chain**, **Market**, and more.

> **Live Web Application:** [Open Streamlit App](https://your-app-name.streamlit.app) _(replace with your deployed link)_

---

## 📌 Project Overview

Financial analysts and risk managers must read lengthy filings to find and organise business risks. Manual review is slow and hard to scale, while risk disclosures follow recognisable language patterns that machine learning can learn.

This project implements a complete multiclass text-classification workflow:

1. **Data Exploration & Cleaning:** Inspecting missing records, removing duplicates, and analysing class balance.
2. **NLP Preprocessing Pipeline:** HTML unescaping and tag removal, URL stripping, lowercasing, punctuation removal, and whitespace normalisation.
3. **Feature Representation:** Sublinear TF-IDF vectorisation with unigrams and bigrams (`ngram_range=(1, 2)`).
4. **Model Benchmarking:** Training and comparing two supervised classifiers (**Logistic Regression** and **Multinomial Naive Bayes**) using Accuracy, Macro Precision, Macro Recall, and Macro F1-Score.
5. **Model Serialisation & Web Deployment:** Saving the best-performing pipeline via `joblib` and deploying an interactive Streamlit interface with real-time probability scores.

---

## 📊 Dataset Information

- **Dataset Name:** SEC EDGAR Filing Risks
- **Source:** [PenumbraAI/sec-edgar-filing-risks on Hugging Face](https://huggingface.co/datasets/PenumbraAI/sec-edgar-filing-risks)
- **Content:** Risk disclosures from SEC Form 10-K filings
- **Input Feature (`X`):** `risk_text`: raw risk disclosure text
- **Target Variable (`y`):** `risk_category`: 14 distinct classes
- **Sample Size:** 2,683 records after cleaning

**Classes:** `competition`, `customer`, `cybersecurity`, `economic`, `financial`, `intellectual_property`, `legal`, `market`, `operational`, `product`, `regulatory`, `staff`, `supply_chain`, `technology`

The raw dataset is not duplicated in this repository. Please download it from the link above.

---

## ⚙️ NLP Preprocessing & Feature Extraction

Raw filings contain HTML remnants, links, punctuation, and inconsistent casing that add noise. Each text goes through the following transformations before vectorisation:

| Step  | Technique                 | Purpose                                                                 |
| ----- | ------------------------- | ----------------------------------------------------------------------- |
| **1** | **HTML Unescaping**       | Converts entities such as `&amp;` into readable characters.             |
| **2** | **Tag Removal**           | Strips leftover HTML tags from the filing text.                         |
| **3** | **URL Removal**           | Removes web links that carry no risk-category signal.                   |
| **4** | **Lowercasing**           | Ensures consistent token matching regardless of capitalisation.         |
| **5** | **Punctuation Removal**   | Keeps only letters, digits, and spaces; normalises whitespace.          |
| **6** | **TF-IDF (`1,2`-grams)**  | Extracts up to 50,000 unigram and bigram features (`min_df=2`, sublinear TF). |

---

## 📈 Model Evaluation & Comparison

Both classifiers were trained on identical TF-IDF features and compared using macro-averaged metrics, which weight all 14 classes equally.

| Model                       | Accuracy   | Macro Precision | Macro Recall | Macro F1   |
| --------------------------- | ---------- | --------------- | ------------ | ---------- |
| **Logistic Regression** ✅  | **74.86%** | **73.17%**      | **76.08%**   | **73.98%** |
| Multinomial Naive Bayes     | 37.06%     | 11.80%          | 12.41%       | 10.01%     |

**Selected model:** Logistic Regression (L2 penalty, `class_weight="balanced"`, `max_iter=2000`, `random_state=42`).

Logistic Regression clearly outperformed Naive Bayes, which struggled to separate the 14 classes. Full results are stored in [`model_evaluation_results.csv`](model_evaluation_results.csv).

---

## 🖥️ Streamlit Application

The app lets a user paste any corporate risk disclosure and returns:

- the **predicted risk category**,
- a **probability table** across all 14 classes,
- a **bar chart** of the model's confidence scores.

**Example input:**
> _Changes in foreign exchange rates may increase the company's operating costs._

---

## 📂 Repository Structure

```
Financial-Disclosure-Corporate-Risk-Intelligence/
├── app.py                        # Streamlit web application
├── best_model_pipeline.joblib    # Serialised TF-IDF + Logistic Regression pipeline (used by app.py)
├── best_classifier.joblib        # Serialised best-performing classifier
├── tfidf_vectorizer.joblib       # Fitted TF-IDF vectorizer
├── model_metadata.json           # Dataset, classes, and selected-model metadata
├── model_evaluation_results.csv  # Model comparison metrics
├── requirements.txt              # Python dependencies for deployment
├── .gitignore                    # Files excluded from version control
└── README.md                     # Project documentation
```

---

## 🚀 Run the Application Locally

**Prerequisites:** Python 3.10 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Financial-Disclosure-Corporate-Risk-Intelligence.git
cd Financial-Disclosure-Corporate-Risk-Intelligence

# 2. (Recommended) Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

> ⚠️ `scikit-learn` is pinned to **1.6.1** because the saved `.joblib` files were created with that version. Other versions may cause warnings or errors when loading the model.

---

## 🛠️ Technologies Used

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (TF-IDF, Logistic Regression, Multinomial Naive Bayes)
- **Model Persistence:** Joblib
- **Web Deployment:** Streamlit, Streamlit Community Cloud

---

## ⚠️ Limitations

- Dataset labels are machine-assigned and have not been human-reviewed, so some may be incorrect.
- The dataset covers US public-company (SEC) disclosures, not other markets such as Pakistan Stock Exchange (PSX) filings.
- Each text receives a single category, although real disclosures often touch several risk types.
- Predictions classify disclosure text only. They do **not** establish actual company risk, legal compliance, fraud, or future financial loss, and are not legal or investment advice.
- A human reviewer should verify important classifications.

---

## 👤 Author

**Ahsan**

## 📚 Dataset Attribution

Dataset: [PenumbraAI/sec-edgar-filing-risks](https://huggingface.co/datasets/PenumbraAI/sec-edgar-filing-risks)
License: CC-BY-4.0 (applies to the dataset, not automatically to this repository's code)
