import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Predictor", page_icon="🔮", layout="wide")

# Load trained model & expected columns
model = joblib.load("churn_model.joblib")
model_columns = joblib.load("model_columns.joblib")

st.title("🔮 Customer Churn Prediction App")
st.markdown("Enter customer details below to predict churn probability using a **Random Forest ML model**.")
st.divider()

# Input form in two clean columns
c1, c2 = st.columns(2)

with c1:
    tenure = st.slider("Tenure (months with company)", 1, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 20.0, 120.0, 75.0, step=0.5)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

with c2:
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No internet"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

# Build input dataframe matching training columns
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

# Predict probability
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
