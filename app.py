import streamlit as st
import joblib
import pandas as pd


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("customer_churn_model.pkl")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM PROFESSIONAL DARK UI
# ============================================================

st.markdown(
    """
<style>

/* ==========================================================
   GLOBAL
   ========================================================== */

.stApp {
    background: #080b10;
    color: #f5f7fa;
}

.block-container {
    max-width: 1200px;
    padding: 3rem 3rem 2rem 3rem;
}


/* ==========================================================
   HEADER
   ========================================================== */

.brand {
    color: #ff4b4b;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}

.main-title {
    color: #f8fafc;
    font-size: 3rem;
    font-weight: 750;
    line-height: 1.1;
    letter-spacing: -1px;
    margin: 0;
}

.subtitle {
    color: #8c97a6;
    font-size: 0.95rem;
    line-height: 1.6;
    max-width: 780px;
    margin-top: 0.8rem;
}


/* ==========================================================
   WORKFLOW
   ========================================================== */

.workflow {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 14px;
    margin: 2.2rem 0 2.5rem 0;
    flex-wrap: wrap;
}

.workflow-box {
    background: #11161e;
    border: 1px solid #252d38;
    border-radius: 12px;
    padding: 15px 24px;
    min-width: 185px;
    text-align: center;
}

.workflow-title {
    color: #f1f5f9;
    font-size: 0.9rem;
    font-weight: 700;
}

.workflow-subtitle {
    color: #737f8d;
    font-size: 0.72rem;
    margin-top: 4px;
}

.workflow-arrow {
    color: #ff4b4b;
    font-size: 1.4rem;
    font-weight: 700;
}


/* ==========================================================
   SECTION CARDS
   ========================================================== */

.section-card {
    background: #0e131a;
    border: 1px solid #202832;
    border-radius: 16px;
    padding: 1.6rem 1.6rem 1.25rem 1.6rem;
    margin-bottom: 1.3rem;
}

.section-title {
    color: #f8fafc;
    font-size: 1.25rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

.section-description {
    color: #788392;
    font-size: 0.8rem;
    line-height: 1.5;
    margin-bottom: 1.2rem;
}


/* ==========================================================
   INPUTS
   ========================================================== */

label {
    color: #cbd5e1 !important;
    font-size: 0.82rem !important;
}

div[data-baseweb="select"] > div {
    background-color: #171c25;
    border-color: #29313d;
}

div[data-baseweb="input"] > div {
    background-color: #171c25;
    border-color: #29313d;
}


/* ==========================================================
   BUTTON
   ========================================================== */

div.stButton > button {
    width: 100%;
    height: 3.2rem;
    border-radius: 10px;
    font-size: 0.95rem;
    font-weight: 700;
    border: none;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    transform: translateY(-1px);
}


/* ==========================================================
   RESULT
   ========================================================== */

.result-heading {
    color: #f8fafc;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 2rem;
    margin-bottom: 1rem;
}

.result-card {
    border-radius: 18px;
    padding: 1.8rem;
    border: 1px solid;
    min-height: 235px;
}

.result-churn {
    background: linear-gradient(
        135deg,
        #321a20,
        #24151a
    );
    border-color: #8f3d4b;
}

.result-stay {
    background: linear-gradient(
        135deg,
        #0d2d22,
        #10231d
    );
    border-color: #267255;
}

.result-label {
    color: #8f9baa;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.result-title {
    color: #f8fafc;
    font-size: 1.6rem;
    font-weight: 750;
    margin-top: 0.45rem;
}

.result-description {
    color: #aab3bf;
    font-size: 0.86rem;
    line-height: 1.6;
    margin-top: 0.6rem;
}


/* ==========================================================
   GAUGE
   ========================================================== */

.gauge-container {
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 235px;
}

.gauge {
    width: 190px;
    height: 190px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}

.gauge-inner {
    width: 145px;
    height: 145px;
    border-radius: 50%;
    background: #0a0e13;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}

.gauge-value {
    color: #f8fafc;
    font-size: 2rem;
    font-weight: 750;
}

.gauge-label {
    color: #7f8a98;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    text-align: center;
}


/* ==========================================================
   METRIC CARDS
   ========================================================== */

.metric-card {
    background: #0e131a;
    border: 1px solid #202832;
    border-radius: 14px;
    padding: 1.15rem;
    min-height: 95px;
}

.metric-label {
    color: #737f8d;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #f8fafc;
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 0.4rem;
}


/* ==========================================================
   INTERPRETATION
   ========================================================== */

.interpretation {
    background: #0e131a;
    border: 1px solid #202832;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    margin-top: 1.2rem;
}

.interpretation-title {
    color: #f8fafc;
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.interpretation-text {
    color: #8994a2;
    font-size: 0.82rem;
    line-height: 1.6;
}


/* ==========================================================
   FOOTER
   ========================================================== */

.footer {
    text-align: center;
    color: #59636f;
    font-size: 0.68rem;
    margin-top: 3rem;
    padding-top: 1.2rem;
    border-top: 1px solid #1b222b;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="brand">MACHINE LEARNING • CUSTOMER ANALYTICS</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Analyze customer information and estimate the likelihood of churn '
    'using a trained Random Forest machine learning model.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# WORKFLOW
# ============================================================

st.markdown(
    """
<div class="workflow">

<div class="workflow-box">
<div class="workflow-title">Customer Data</div>
<div class="workflow-subtitle">Profile & services</div>
</div>

<div class="workflow-arrow">→</div>

<div class="workflow-box">
<div class="workflow-title">ML Model</div>
<div class="workflow-subtitle">Random Forest</div>
</div>

<div class="workflow-arrow">→</div>

<div class="workflow-box">
<div class="workflow-title">Churn Risk</div>
<div class="workflow-subtitle">Prediction & probability</div>
</div>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.markdown(
    """
<div class="section-card">

<div class="section-title">
Customer Information
</div>

<div class="section-description">
Basic customer profile and relationship information.
</div>

</div>
""",
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col2:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

with col3:
    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12
    )

col1, col2 = st.columns(2)

with col1:
    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

with col2:
    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )


# ============================================================
# SERVICES
# ============================================================

st.markdown(
    """
<div class="section-card">

<div class="section-title">
Services
</div>

<div class="section-description">
Customer subscription and service information.
</div>

</div>
""",
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

with col2:

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col3:

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


# ============================================================
# ACCOUNT INFORMATION
# ============================================================

st.markdown(
    """
<div class="section-card">

<div class="section-title">
Account Information
</div>

<div class="section-description">
Contract, billing and payment information.
</div>

</div>
""",
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with col2:

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col3:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

col1, col2 = st.columns(2)

with col1:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

with col2:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=800.0
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

left, center, right = st.columns([1, 1.4, 1])

with center:

    predict_button = st.button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    )


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # CREATE CUSTOMER DATA
    # --------------------------------------------------------

    customer_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(customer_data)[0][1]

    churn_probability = probability * 100


    # --------------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------------

    if churn_probability < 30:
        risk_level = "Low Risk"
    elif churn_probability < 60:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"


    # --------------------------------------------------------
    # RESULT HEADING
    # --------------------------------------------------------

    st.markdown(
        '<div class="result-heading">Prediction Result</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # RESULT + GAUGE
    # --------------------------------------------------------

    result_col, gauge_col = st.columns([1.35, 1])


    # --------------------------------------------------------
    # RESULT CARD
    # --------------------------------------------------------

    with result_col:

        if prediction == 1:

            st.markdown(
                f"""
<div class="result-card result-churn">

<div class="result-label">
Prediction
</div>

<div class="result-title">
Customer is likely to churn
</div>

<div class="result-description">
Based on the entered customer information, the trained model
estimates a higher likelihood of churn.
</div>

<br>

<div class="result-label">
Risk Level
</div>

<div class="result-title">
{risk_level}
</div>

</div>
""",
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
<div class="result-card result-stay">

<div class="result-label">
Prediction
</div>

<div class="result-title">
Customer is likely to stay
</div>

<div class="result-description">
Based on the entered customer information, the trained model
estimates a lower likelihood of churn.
</div>

<br>

<div class="result-label">
Risk Level
</div>

<div class="result-title">
{risk_level}
</div>

</div>
""",
                unsafe_allow_html=True
            )


    # --------------------------------------------------------
    # PROBABILITY GAUGE
    # --------------------------------------------------------

    with gauge_col:

        angle = churn_probability * 3.6

        if churn_probability < 30:
            gauge_color = "#22c55e"

        elif churn_probability < 60:
            gauge_color = "#f59e0b"

        else:
            gauge_color = "#ff4b4b"

        st.markdown(
            f"""
<div class="gauge-container">

<div
class="gauge"
style="
background:
conic-gradient(
{gauge_color} {angle}deg,
#202732 {angle}deg 360deg
);
">

<div class="gauge-inner">

<div class="gauge-value">
{churn_probability:.2f}%
</div>

<div class="gauge-label">
Churn Probability
</div>

</div>

</div>

</div>
""",
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # SUMMARY CARDS
    # --------------------------------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
<div class="metric-card">

<div class="metric-label">
Prediction
</div>

<div class="metric-value">
{"Churn" if prediction == 1 else "Stay"}
</div>

</div>
""",
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
<div class="metric-card">

<div class="metric-label">
Risk Level
</div>

<div class="metric-value">
{risk_level}
</div>

</div>
""",
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            """
<div class="metric-card">

<div class="metric-label">
Machine Learning Model
</div>

<div class="metric-value">
Random Forest
</div>

</div>
""",
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    st.markdown(
        f"""
<div class="interpretation">

<div class="interpretation-title">
Result Interpretation
</div>

<div class="interpretation-text">
The model estimated a churn probability of
<strong>{churn_probability:.2f}%</strong>
for the entered customer information.
This probability is the model's estimated likelihood of churn
based on the input features.
</div>

</div>
""",
        unsafe_allow_html=True
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
<div class="footer">
Customer Churn Prediction
&nbsp;•&nbsp;
Machine Learning Web Application
&nbsp;•&nbsp;
Random Forest Model
</div>
""",
    unsafe_allow_html=True
)