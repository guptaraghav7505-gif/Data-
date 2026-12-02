"""Customer Churn Predictor: single-file Streamlit app.

Dataset download, model training and prediction UI are all in this one file.
Run locally:  streamlit run streamlit_app.py
"""
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges"]
CATEGORICAL = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "TechSupport",
]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")


@st.cache_data(show_spinner="Dataset load ho raha hai...")
def load_data():
    try:
        return pd.read_csv(DATA_URL)
    except Exception:
        return None


@st.cache_resource(show_spinner="Model train ho raha hai (sirf pehli baar)...")
def train_model(df):
    X = df[NUMERIC + CATEGORICAL]
    y = (df["Churn"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", "passthrough", NUMERIC),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                    ]
                ),
            ),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return model, auc


st.title("📉 Customer Churn Predictor")
st.write("Customer ki details bharo aur dekho ki wo company chhodne ka kitna chance rakhta hai.")

df = load_data()
if df is None:
    st.warning("Dataset internet se load nahi hua. Telco Churn CSV yahan upload karo.")
    uploaded = st.file_uploader("Telco Customer Churn CSV", type="csv")
    if uploaded is None:
        st.stop()
    df = pd.read_csv(uploaded)

model, auc = train_model(df)
st.caption(f"Model: Random Forest | Test ROC-AUC: {auc:.3f}")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
    senior = st.selectbox("Senior citizen?", ["No", "Yes"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])

with col2:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    payment = st.selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

if st.button("Predict"):
    row = pd.DataFrame(
        [
            {
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "tenure": tenure,
                "MonthlyCharges": monthly,
                "Contract": contract,
                "InternetService": internet,
                "PaymentMethod": payment,
                "PaperlessBilling": paperless,
                "TechSupport": tech_support,
            }
        ]
    )
    chance = model.predict_proba(row)[0][1]

    st.metric("Churn probability", f"{chance:.0%}")
    st.progress(float(chance))

    if chance >= 0.5:
        st.error("High risk: ye customer churn kar sakta hai. Retention offer dene ka socho.")
    elif chance >= 0.3:
        st.warning("Medium risk: customer par nazar rakho.")
    else:
        st.success("Low risk: customer ke rukne ke chances achhe hain.")
