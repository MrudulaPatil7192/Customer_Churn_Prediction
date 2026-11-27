import os
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Customer Churn Analytics & Prediction",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = "AdaBoost_model.pkl"  # Change to your exact .pkl filename if different

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Last Interaction",
]

GENDER_MAP = {"Female": 0, "Male": 1}
SUBSCRIPTION_MAP = {"Basic": 0, "Standard": 1, "Premium": 2}
CONTRACT_MAP = {"Monthly": 0, "Quarterly": 1, "Annual": 2}


@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None, f"Model file '{path}' not found in repository root."
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model, None
    except Exception as exc:
        return None, str(exc)


@st.cache_data
def generate_portfolio_sample(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Age": rng.integers(18, 70, size=n),
        "Gender": rng.choice(["Female", "Male"], size=n),
        "Tenure": rng.integers(1, 60, size=n),
        "Usage Frequency": rng.integers(1, 30, size=n),
        "Support Calls": rng.integers(0, 10, size=n),
        "Payment Delay": rng.integers(0, 30, size=n),
        "Subscription Type": rng.choice(["Basic", "Standard", "Premium"], size=n),
        "Contract Length": rng.choice(["Monthly", "Quarterly", "Annual"], size=n),
        "Total Spend": np.round(rng.uniform(100, 1000, size=n), 2),
        "Last Interaction": rng.integers(1, 30, size=n),
    })
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    if encoded["Gender"].dtype == object:
        encoded["Gender"] = encoded["Gender"].map(GENDER_MAP).fillna(0)
    if encoded["Subscription Type"].dtype == object:
        encoded["Subscription Type"] = encoded["Subscription Type"].map(SUBSCRIPTION_MAP).fillna(0)
    if encoded["Contract Length"].dtype == object:
        encoded["Contract Length"] = encoded["Contract Length"].map(CONTRACT_MAP).fillna(0)
    return encoded[FEATURE_COLUMNS]


model, load_error = load_model(MODEL_PATH)

st.title("Customer Churn Prediction & Executive Dashboard")

if load_error:
    st.error(f"Model load issue: {load_error}")
else:
    st.success("Loaded AdaBoostClassifier (scikit-learn 1.6.1) successfully.")

tab_predict, tab_bi, tab_powerbi = st.tabs(
    ["🎯 Live Churn Predictor", "📊 Interactive BI Dashboard", "🔗 Power BI Report"]
)

# --- TAB 1: SINGLE & BATCH PREDICTION ---
with tab_predict:
    st.subheader("Single Customer Risk Scoring")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 80, 35)
        gender = st.selectbox("Gender", list(GENDER_MAP.keys()))
        tenure = st.slider("Tenure (Months)", 1, 60, 18)
        usage_freq = st.slider("Usage Frequency", 1, 30, 14)

    with col2:
        support_calls = st.slider("Support Calls", 0, 10, 2)
        payment_delay = st.slider("Payment Delay (Days)", 0, 30, 5)
        sub_type = st.selectbox("Subscription Type", list(SUBSCRIPTION_MAP.keys()))

    with col3:
        contract_len = st.selectbox("Contract Length", list(CONTRACT_MAP.keys()))
        total_spend = st.number_input("Total Spend ($)", min_value=0.0, max_value=10000.0, value=520.0, step=10.0)
        last_interaction = st.slider("Last Interaction (Days Ago)", 1, 30, 10)

    input_df = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Usage Frequency": usage_freq,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Subscription Type": sub_type,
        "Contract Length": contract_len,
        "Total Spend": total_spend,
        "Last Interaction": last_interaction,
    }])

    if st.button("Predict Churn Risk", type="primary"):
        if model is None:
            st.warning("Upload pipe.pkl to the repository root to run live predictions.")
        else:
            X_input = encode_features(input_df)
            pred = int(model.predict(X_input)[0])
            prob = float(model.predict_proba(X_input)[0][1]) if hasattr(model, "predict_proba") else float(pred)

            res_col1, res_col2 = st.columns([1, 2])
            with res_col1:
                if pred == 1:
                    st.error(f"High Churn Risk ({prob:.1%})")
                else:
                    st.success(f"Low Churn Risk ({prob:.1%})")
                st.metric("Predicted Class", "Churn (1)" if pred == 1 else "Retain (0)")
                st.metric("Churn Probability", f"{prob:.1%}")

            with res_col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    title={"text": "Churn Risk Score (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#d9534f" if prob >= 0.5 else "#2e7d32"},
                        "steps": [
                            {"range": [0, 40], "color": "#e8f5e9"},
                            {"range": [40, 70], "color": "#fff8e1"},
                            {"range": [70, 100], "color": "#ffebee"},
                        ],
                    },
                ))
                fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

# --- TAB 2: POWER BI-STYLE INTERACTIVE ANALYTICS ---
with tab_bi:
    st.subheader("Portfolio Churn Overview (Upload CSV or Explore Scored Data)")
    uploaded = st.file_uploader("Upload customer dataset (.csv) with the 10 model features", type=["csv"])
    df_bi = pd.read_csv(uploaded) if uploaded is not None else generate_portfolio_sample()

    if model is not None and all(c in df_bi.columns for c in FEATURE_COLUMNS):
        X_bi = encode_features(df_bi)
        df_bi["Churn Prediction"] = model.predict(X_bi)
        if hasattr(model, "predict_proba"):
            df_bi["Churn Probability"] = model.predict_proba(X_bi)[:, 1]
    else:
        df_bi["Churn Prediction"] = ((df_bi["Support Calls"] > 4) | (df_bi["Payment Delay"] > 15)).astype(int)
        df_bi["Churn Probability"] = np.clip(
            (df_bi["Support Calls"] * 0.08 + df_bi["Payment Delay"] * 0.02), 0.05, 0.95
        )

    # Slicers
    s1, s2, s3 = st.columns(3)
    with s1:
        sel_sub = st.multiselect("Subscription Type", df_bi["Subscription Type"].unique(), default=list(df_bi["Subscription Type"].unique()))
    with s2:
        sel_contract = st.multiselect("Contract Length", df_bi["Contract Length"].unique(), default=list(df_bi["Contract Length"].unique()))
    with s3:
        sel_gender = st.multiselect("Gender", df_bi["Gender"].unique(), default=list(df_bi["Gender"].unique()))

    filtered = df_bi[
        df_bi["Subscription Type"].isin(sel_sub)
        & df_bi["Contract Length"].isin(sel_contract)
        & df_bi["Gender"].isin(sel_gender)
    ]

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(filtered):,}")
    k2.metric("Predicted Churn Rate", f"{filtered['Churn Prediction'].mean():.1%}" if len(filtered) else "0.0%")
    k3.metric("Avg Total Spend", f"${filtered['Total Spend'].mean():,.2f}" if len(filtered) else "$0.00")
    k4.metric("Avg Support Calls", f"{filtered['Support Calls'].mean():.1f}" if len(filtered) else "0.0")

    # Visuals Row
    c1, c2 = st.columns(2)
    with c1:
        by_contract = filtered.groupby("Contract Length", as_index=False)["Churn Prediction"].mean()
        by_contract["Churn Rate (%)"] = by_contract["Churn Prediction"] * 100
        fig_bar = px.bar(
            by_contract,
            x="Contract Length",
            y="Churn Rate (%)",
            color="Contract Length",
            title="Churn Rate by Contract Length",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            filtered,
            x="Support Calls",
            y="Total Spend",
            color=filtered["Churn Prediction"].map({0: "Retain", 1: "Churn"}),
            title="Support Calls vs. Total Spend by Churn Risk",
            opacity=0.75,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    if model is not None and hasattr(model, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="AdaBoost Feature Importance")
        st.plotly_chart(fig_imp, use_container_width=True)

# --- TAB 3: POWER BI EMBED ---
with tab_powerbi:
    st.subheader("Embed Your Published Power BI Dashboard")
    st.markdown(
        "1. Open your report in **Power BI Desktop** and click **Home -> Publish** to Power BI Service.\n"
        "2. In **app.powerbi.com**, open the report and click **File -> Embed report -> Website or portal** (or **Publish to web**).\n"
        "3. Paste the embed URL below to render your live Power BI report inside this app."
    )
    pbi_url = st.text_input("Power BI Embed URL", placeholder="https://app.powerbi.com/reportEmbed?reportId=...")
    if pbi_url:
        components.iframe(pbi_url, height=650, scrolling=True)
