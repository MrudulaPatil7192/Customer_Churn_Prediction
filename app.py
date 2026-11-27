import os
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Customer Churn User & BI Dashboard",
    page_icon="📊",
    layout="wide",
)

CANDIDATE_MODEL_PATHS = ["pipe.pkl", "AdaBoost_model.pkl", "model.pkl"]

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

GENDER_MAP = {"Female": 0.0, "Male": 1.0}
SUBSCRIPTION_MAP = {"Basic": 0.0, "Standard": 1.0, "Premium": 2.0}
CONTRACT_MAP = {"Monthly": 0.0, "Quarterly": 1.0, "Annual": 2.0}


def resolve_model_path() -> str | None:
    for p in CANDIDATE_MODEL_PATHS:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource
def load_model():
    found_path = resolve_model_path()
    if found_path is None:
        return None, None, "No model file ('pipe.pkl' or 'AdaBoost_model.pkl') found in repository root."
    try:
        with open(found_path, "rb") as f:
            model = pickle.load(f)
        return model, found_path, None
    except Exception as exc:
        return None, found_path, str(exc)


@st.cache_data
def generate_sample_customers(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "Customer ID": [f"CUST-{1000 + i}" for i in range(n)],
        "Age": rng.integers(18, 70, size=n),
        "Gender": rng.choice(["Female", "Male"], size=n),
        "Tenure": rng.integers(1, 60, size=n),
        "Usage Frequency": rng.integers(1, 30, size=n),
        "Support Calls": rng.integers(0, 10, size=n),
        "Payment Delay": rng.integers(0, 30, size=n),
        "Subscription Type": rng.choice(["Basic", "Standard", "Premium"], size=n),
        "Contract Length": rng.choice(["Monthly", "Quarterly", "Annual"], size=n),
        "Total Spend": np.round(rng.uniform(100, 1200, size=n), 2),
        "Last Interaction": rng.integers(1, 30, size=n),
    })


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    if "Gender" in encoded.columns and encoded["Gender"].dtype == object:
        encoded["Gender"] = encoded["Gender"].map(GENDER_MAP).fillna(0.0)
    if "Subscription Type" in encoded.columns and encoded["Subscription Type"].dtype == object:
        encoded["Subscription Type"] = encoded["Subscription Type"].map(SUBSCRIPTION_MAP).fillna(0.0)
    if "Contract Length" in encoded.columns and encoded["Contract Length"].dtype == object:
        encoded["Contract Length"] = encoded["Contract Length"].map(CONTRACT_MAP).fillna(0.0)

    X = encoded[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float64)
    return X


def heuristic_churn_prob(df: pd.DataFrame) -> np.ndarray:
    prob = (
        0.12
        + (df["Support Calls"].to_numpy() >= 4).astype(float) * 0.35
        + (df["Payment Delay"].to_numpy() >= 15).astype(float) * 0.25
        + (df["Contract Length"].astype(str).to_numpy() == "Monthly").astype(float) * 0.15
        - (df["Tenure"].to_numpy() >= 24).astype(float) * 0.15
    )
    return np.clip(prob, 0.03, 0.97)


def score_dataframe(df: pd.DataFrame, model):
    scored = df.copy()
    used_model = False

    if model is not None and all(c in scored.columns for c in FEATURE_COLUMNS):
        try:
            X = encode_features(scored)
            preds = np.asarray(model.predict(X)).ravel()
            if hasattr(model, "predict_proba"):
                proba = np.asarray(model.predict_proba(X))
                probs = proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else preds.astype(float)
            else:
                probs = preds.astype(float)

            scored["Churn Prediction"] = preds.astype(int)
            scored["Churn Probability"] = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
            used_model = True
        except Exception as exc:
            st.warning(f"Model inference fallback active due to environment/array error: {exc}")

    if not used_model:
        probs = heuristic_churn_prob(scored)
        scored["Churn Probability"] = np.round(probs, 4)
        scored["Churn Prediction"] = (scored["Churn Probability"] >= 0.5).astype(int)

    scored["Risk Level"] = pd.cut(
        scored["Churn Probability"],
        bins=[-0.01, 0.39, 0.69, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    return scored, used_model


model, loaded_path, load_error = load_model()

st.title("Customer Churn Interactive User & Power BI Dashboard")

if load_error:
    st.warning(f"Model notice: {load_error}")
else:
    st.success(f"Loaded `{loaded_path}` successfully.")

tab_user, tab_bi, tab_pbi = st.tabs([
    "👤 Interactive User Dashboard",
    "📈 Portfolio Analytics & Batch Scoring",
    "📊 Power BI Dashboard",
])

# --- TAB 1: INTERACTIVE USER DASHBOARD ---
with tab_user:
    st.subheader("Customer Profile & Live Retention Simulator")
    left_ctrl, right_view = st.columns([1.15, 1.85], gap="large")

    with left_ctrl:
        st.markdown("**Customer Attributes**")
        c_a, c_b = st.columns(2)
        with c_a:
            age = st.slider("Age", 18, 80, 35)
            gender = st.selectbox("Gender", list(GENDER_MAP.keys()))
            tenure = st.slider("Tenure (Months)", 1, 60, 18)
            usage_freq = st.slider("Usage Frequency", 1, 30, 14)
            support_calls = st.slider("Support Calls", 0, 10, 2)
        with c_b:
            payment_delay = st.slider("Payment Delay (Days)", 0, 30, 5)
            sub_type = st.selectbox("Subscription Type", list(SUBSCRIPTION_MAP.keys()))
            contract_len = st.selectbox("Contract Length", list(CONTRACT_MAP.keys()))
            total_spend = st.number_input("Total Spend ($)", min_value=0.0, max_value=10000.0, value=520.0, step=10.0)
            last_interaction = st.slider("Last Interaction (Days Ago)", 1, 30, 10)

    user_row = pd.DataFrame([{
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

    scored_user, used_model = score_dataframe(user_row, model)
    prob = float(scored_user["Churn Probability"].iloc[0])
    pred = int(scored_user["Churn Prediction"].iloc[0])
    risk_label = str(scored_user["Risk Level"].iloc[0])

    with right_view:
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Probability", f"{prob:.1%}")
        m2.metric("Risk Tier", risk_label)
        m3.metric("Predicted Outcome", "Likely to Churn" if pred == 1 else "Likely to Retain")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(prob * 100, 1),
            delta={"reference": 35, "suffix": "% vs avg"},
            title={"text": "Individual Customer Churn Risk (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#c62828" if prob >= 0.7 else ("#ef6c00" if prob >= 0.4 else "#2e7d32")},
                "steps": [
                    {"range": [0, 40], "color": "#e8f5e9"},
                    {"range": [40, 70], "color": "#fff8e1"},
                    {"range": [70, 100], "color": "#ffebee"},
                ],
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.caption(f"Scoring engine: {'Trained AdaBoost Model' if used_model else 'Rule-Based Fallback'}")

        st.markdown("**Recommended Retention Actions**")
        if prob >= 0.7:
            st.error("High Risk: Assign priority retention outreach, offer contract upgrade incentive, and review open support tickets.")
        elif prob >= 0.4:
            st.warning("Moderate Risk: Prompt usage check-in, send payment reminder options, and highlight subscription benefits.")
        else:
            st.success("Low Risk: Maintain standard engagement cadence and invite loyalty/referral feedback.")

# --- TAB 2: PORTFOLIO ANALYTICS & BATCH SCORING ---
with tab_bi:
    st.subheader("Interactive Customer Cohort Explorer")
    uploaded_csv = st.file_uploader("Upload customer CSV (optional)", type=["csv"])
    raw_df = pd.read_csv(uploaded_csv) if uploaded_csv is not None else generate_sample_customers()
    scored_df, _ = score_dataframe(raw_df, model)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_contract = st.multiselect("Contract Length", scored_df["Contract Length"].unique(), default=list(scored_df["Contract Length"].unique()))
    with f2:
        sel_sub = st.multiselect("Subscription Type", scored_df["Subscription Type"].unique(), default=list(scored_df["Subscription Type"].unique()))
    with f3:
        sel_gender = st.multiselect("Gender", scored_df["Gender"].unique(), default=list(scored_df["Gender"].unique()))
    with f4:
        sel_risk = st.multiselect("Risk Level", ["Low Risk", "Medium Risk", "High Risk"], default=["Low Risk", "Medium Risk", "High Risk"])

    filtered = scored_df[
        scored_df["Contract Length"].isin(sel_contract)
        & scored_df["Subscription Type"].isin(sel_sub)
        & scored_df["Gender"].isin(sel_gender)
        & scored_df["Risk Level"].astype(str).isin(sel_risk)
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Customers", f"{len(filtered):,}")
    k2.metric("Mean Churn Probability", f"{filtered['Churn Probability'].mean():.1%}" if len(filtered) else "0.0%")
    k3.metric("High-Risk Customers", f"{(filtered['Risk Level'] == 'High Risk').sum():,}")
    k4.metric("Total Spend in View", f"${filtered['Total Spend'].sum():,.0f}" if len(filtered) else "$0")

    c1, c2 = st.columns(2)
    with c1:
        risk_counts = filtered["Risk Level"].value_counts().reset_index()
        risk_counts.columns = ["Risk Level", "Count"]
        fig_donut = px.pie(risk_counts, names="Risk Level", values="Count", hole=0.45, title="Customers by Churn Risk Tier")
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        grp_sub = filtered.groupby("Subscription Type", as_index=False)["Churn Probability"].mean()
        grp_sub["Avg Churn Risk (%)"] = grp_sub["Churn Probability"] * 100
        fig_sub = px.bar(grp_sub, x="Subscription Type", y="Avg Churn Risk (%)", color="Subscription Type", title="Average Churn Risk by Subscription Type")
        st.plotly_chart(fig_sub, use_container_width=True)

    st.dataframe(filtered.head(100), use_container_width=True)
    st.download_button(
        "Download Scored Customers CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="churn_scored_customers.csv",
        mime="text/csv",
    )

# --- TAB 3: POWER BI DASHBOARD ---
with tab_pbi:
    st.subheader("Power BI Embedded Report")
    st.markdown(
        "Paste a Power BI Service embed URL (`https://app.powerbi.com/reportEmbed?...` or a **Publish to web** URL) to display your Power BI report directly inside this tab:"
    )
    default_pbi_url = os.environ.get("POWER_BI_EMBED_URL", "")
    pbi_url = st.text_input("Power BI Embed URL", value=default_pbi_url, placeholder="https://app.powerbi.com/reportEmbed?reportId=...")
    if pbi_url.strip():
        components.iframe(pbi_url.strip(), height=680, scrolling=True)
    else:
        st.info("Tip: In Power BI Desktop, click **Publish** to Power BI Service, then in Power BI Service use **File -> Embed report -> Website or portal** (or **Publish to web**) and paste the link above.")
