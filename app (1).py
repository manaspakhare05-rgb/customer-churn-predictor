import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Predictor", page_icon="🔮", layout="wide")

@st.cache_resource
def load_and_train_model():
    np.random.seed(42)
    n = 2500

    tenure = np.random.randint(1, 73, n)
    monthly_charges = np.round(np.random.uniform(25, 120, n), 2)
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = np.random.choice(["Fiber optic", "DSL", "No internet"], n, p=[0.45, 0.35, 0.20])
    tech_support = np.random.choice(["Yes", "No"], n, p=[0.35, 0.65])
    payment = np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)

    churn_prob = (
        0.12
        + (contract == "Month-to-month") * 0.28
        + (internet == "Fiber optic") * 0.14
        + (tech_support == "No") * 0.12
        + (payment == "Electronic check") * 0.10
        + (monthly_charges > 80) * 0.12
        - (tenure / 72) * 0.32
    )
    churn_prob = np.clip(churn_prob, 0.05, 0.92)
    churn = np.random.binomial(1, churn_prob)

    df = pd.DataFrame({
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "Contract": contract,
        "InternetService": internet,
        "TechSupport": tech_support,
        "PaymentMethod": payment,
        "Churn": churn
    })

    X = pd.get_dummies(df.drop("Churn", axis=1), drop_first=False)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    return model, list(X.columns)

model, model_columns = load_and_train_model()

st.title("🔮 Customer Churn Prediction App")
st.markdown("Enter customer details below to predict churn probability using a **Random Forest ML model**.")
st.divider()

c1, c2 = st.columns(2)

with c1:
    tenure = st.slider("Tenure (months with company)", 1, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 20.0, 120.0, 75.0, step=0.5)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

with c2:
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No internet"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

input_dict = {
    "Tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "Contract": contract,
    "InternetService": internet,
    "TechSupport": tech_support,
    "PaymentMethod": payment,
}
input_df = pd.DataFrame([input_dict])
input_encoded = pd.get_dummies(input_df).reindex(columns=model_columns, fill_value=0)

prob = model.predict_proba(input_encoded)[0][1]
churn_pct = round(prob * 100, 1)

st.divider()
res1, res2 = st.columns((1, 1.3))

with res1:
    st.subheader("Prediction Result")
    if churn_pct >= 60:
        st.error(f"### High Churn Risk ({churn_pct}%)")
        st.write("**Recommended Action:** Offer a 12-month contract discount or complimentary tech support to retain this customer.")
    elif churn_pct >= 35:
        st.warning(f"### Moderate Churn Risk ({churn_pct}%)")
        st.write("**Recommended Action:** Check in with a satisfaction survey and highlight loyalty benefits.")
    else:
        st.success(f"### Low Churn Risk ({churn_pct}%)")
        st.write("**Recommended Action:** Customer appears stable—great candidate for an upsell or referral program.")

with res2:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=churn_pct,
        number={"suffix": "%"},
        title={"text": "Churn Probability Gauge"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#FF5252" if churn_pct >= 60 else ("#FFD740" if churn_pct >= 35 else "#00E676")},
            "steps": [
                {"range": [0, 35], "color": "rgba(0, 230, 118, 0.2)"},
                {"range": [35, 60], "color": "rgba(255, 215, 64, 0.2)"},
                {"range": [60, 100], "color": "rgba(255, 82, 82, 0.2)"}
            ]
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
