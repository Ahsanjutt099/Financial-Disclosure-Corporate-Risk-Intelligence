import re
import html
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Financial Disclosure & Corporate Risk Intelligence",
    page_icon="📊",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("best_model_pipeline.joblib")

def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

st.title("Financial Disclosure & Corporate Risk Intelligence")
st.write(
    "Enter a corporate risk disclosure. The NLP model will predict "
    "the risk category that best matches the text."
)

st.info(
    "This is an educational text-classification prototype. "
    "It organises disclosed text for human review; it does not determine "
    "actual company risk or provide legal or investment advice."
)

pipeline = load_model()

risk_text = st.text_area(
    "Corporate risk disclosure",
    placeholder=(
        "Example: Changes in foreign exchange rates may increase "
        "the company's operating costs."
    ),
    height=180
)

if st.button("Classify risk", type="primary", use_container_width=True):
    cleaned_text = clean_text(risk_text)

    if not cleaned_text:
        st.warning("Please enter a risk disclosure.")
    else:
        predicted_class = pipeline.predict([cleaned_text])[0]
        st.success(f"Predicted risk category: **{predicted_class}**")

        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba([cleaned_text])[0]
            classes = pipeline.named_steps["classifier"].classes_

            probability_table = pd.DataFrame({
                "Risk category": classes,
                "Model probability": probabilities
            }).sort_values("Model probability", ascending=False)

            st.subheader("Model probability scores")
            st.dataframe(
                probability_table.style.format(
                    {"Model probability": "{:.1%}"}
                ),
                use_container_width=True,
                hide_index=True
            )

            chart_data = probability_table.set_index("Risk category")
            st.bar_chart(chart_data["Model probability"])

st.divider()
st.caption(
    "Predictions are based on patterns in the training dataset. "
    "A human reviewer should verify important classifications."
)
