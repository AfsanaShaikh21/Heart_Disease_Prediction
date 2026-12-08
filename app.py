
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from supabase import create_client


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="HeartCare | Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# SUPABASE CONNECTION
# =====================================================

SUPABASE_URL = st.secrets["SUPABASE_URL"].strip().rstrip("/")
SUPABASE_KEY = st.secrets["SUPABASE_KEY"].strip()

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


# =====================================================
# LOAD MACHINE LEARNING MODEL
# =====================================================

model = joblib.load("Logistic_Regression_Heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FB;
    color: #172B4D;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}


/* Sidebar */

[data-testid="stSidebar"] {
    background:  #087F5B !important;
}

/* Reduce sidebar overall padding */
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0rem;
    
}

/* Remove unnecessary top margin from first element */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:first-child {
    margin-top: 0rem !important;
}

/* Sidebar normal text */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    font-size: 16px !important;
    line-height: 1.5 !important;
}

/* Remove unnecessary top margin from first element */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #b8e1dd;
    font-size: 18px !important;
}


/* Reduce vertical gaps between elements */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
     padding-top: 0rem !important;
    gap: 1rem;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Navigation radio buttons */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    gap: 2px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 4px 10px;
    border-radius: 8px;
    margin-bottom: 2px;
}

/* Navigation options */
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 19px !important;
    font-weight: 600 !important;
}

/* Reduce divider spacing */
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.25);
    margin-top: 2px;
    margin-bottom: 2px;
}

/* Reduce heading spacing */
[data-testid="stSidebar"] h2 {
    margin-top: 2px;
    margin-bottom: 2px;
}

/* Reduce paragraph spacing */
[data-testid="stSidebar"] p {
    margin-bottom: 4px;
}


[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #066B4B;
    border-radius: 8px;
}




/* Headings */

.page-title {
    font-size: 32px;
    font-weight: 800;
    color: #102A43;
    margin-bottom: 5px;
}

.page-subtitle {
    font-size: 14px;
    color: #64748B;
    margin-bottom: 28px;
}

.section-heading {
    font-size: 20px;
    font-weight: 700;
    color: #102A43;
    margin-top: 12px;
    margin-bottom: 15px;
}

/* Metric cards */

.metric-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 500;
}

.metric-value {
    color: #102A43;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

/* Result cards */

.result-card {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    margin-bottom: 15px;
}

.result-label {
    color: #64748B;
    font-size: 13px;
}

.result-value {
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

/* Form */

[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 25px;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
}

div.stFormSubmitButton > button {
    background: #066B4B;
    color: white;
    border: none;
    border-radius: 9px;
    height: 4px;
    font-weight: 700;
    width: 100%;
}

div.stFormSubmitButton > button:hover {
    background: #087F5B;
    color: white;
}

/* Regular buttons */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

/* Inputs */

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 8px;
}

/* Tables */

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

/* Footer */

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding-top: 25px;
}

.coolicons--heart-pulse-bulk {
  display: inline-block;
  width: 50px;
  height: 50px;
  background-repeat: no-repeat;
  background-size: 100% 100%;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cg fill='%23f80505'%3E%3Cpath fill-opacity='.4' d='M12 5.247a6.24 6.24 0 0 1 3.552-1.939c2.656-.469 5.187.78 6.089 3.393c.254.738.359 1.52.359 2.299c-.001 1.72-.645 3.359-1.565 4.791c-.895 1.391-2.038 2.61-3.271 3.706a29 29 0 0 1-3.203 2.46c-.482.321-.969.636-1.475.917a1 1 0 0 1-.972 0a22 22 0 0 1-1.475-.917a29 29 0 0 1-3.203-2.46c-1.233-1.096-2.376-2.315-3.271-3.706C2.645 12.359 2.001 10.72 2 9c0-.779.105-1.561.359-2.299c.902-2.613 3.433-3.862 6.089-3.393A6.24 6.24 0 0 1 12 5.247'/%3E%3Cpath d='m6.279 11l.772-2.316a1 1 0 0 1 1.898 0L10 11.838l.051-.154A1 1 0 0 1 11 11h9a1 1 0 0 1 0 2h-8.279l-.772 2.316a1 1 0 0 1-1.898 0L8 12.162l-.051.154A1 1 0 0 1 7 13H4a1 1 0 0 1 0-2Z'/%3E%3C/g%3E%3C/svg%3E");
}


</style>
""", unsafe_allow_html=True)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_history():

    response = (
        supabase.table("patient_history")
        .select("*")
        .order("created_at", desc=True)
        .limit(500)
        .execute()
    )

    return pd.DataFrame(response.data)


def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def result_card(label, value, color="#070707"):

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{label}</div>
            <div class="result-value" style="color:{color}">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_header(title, subtitle):

    st.markdown(
        f'<div class="page-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def make_gauge(probability):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={
                "suffix": "%",
                "font": {
                    "size": 38,
                    "color": "#104337"
                }
            },
            title={
                "text": "Model Probability of Class 1",
                "font": {
                    "size": 15,
                    "color": "#64748B"
                }
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1
                },
                "bar": {
                    "color": "#087E8B",
                    "thickness": 0.25
                },
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {
                        "range": [0, 50],
                        "color": "#DDF3E4"
                    },
                    {
                        "range": [50, 100],
                        "color": "#FCE8E8"
                    }
                ]
            }
        )
    )

    fig.update_layout(
        height=280,
        paper_bgcolor="#FFFFFF",
        margin=dict(l=25, r=25, t=60, b=15)
    )

    return fig


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:0px 5px; margin-top:-20px;">
            <div style="font-size:30px;"><span class="coolicons--heart-pulse-bulk"></span></div>
            <div style="font-size:50px;font-weight:800;color:#062925;">
                HeartCare
            </div>
            <div style="font-size:20px;color:#b8e1dd">
                HEART HEALTH ANALYTICS
            </div>
            <div style="font-size:16px;color:#b8e1dd;">
                This application uses Machine Learning to predict the likelihood of heart disease based on health parameters.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    # st.subheader("Navigation")

    selected_page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "New Prediction",
            "Patient History"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.caption("MACHINE LEARNING MODEL")
    st.write("Logistic Regression")
    st.write("**Category:** Classification")
    st.write("**Purpose:** Heart Disease Prediction")
    
    st.markdown("---")

    st.caption("Built with Python and Streamlit")

# =====================================================
# DASHBOARD PAGE
# =====================================================

if selected_page == "Dashboard":

    page_header(
        "Dashboard",
        "Welcome to HeartCare. Monitor prediction activity and patient records."
    )

    try:

        history_df = get_history()

        if not history_df.empty:

            total = len(history_df)

            high_count = int(
                (history_df["prediction"] == 1).sum()
            )

            low_count = int(
                (history_df["prediction"] == 0).sum()
            )

            average_probability = float(
                pd.to_numeric(
                    history_df["probability"],
                    errors="coerce"
                ).mean()
            )

        else:

            total = 0
            high_count = 0
            low_count = 0
            average_probability = 0

        # Metrics

        st.markdown("### Key Statistics")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Total Predictions", total)

        with c2:
            metric_card("Higher Likelihood", high_count)

        with c3:
            metric_card("Lower Likelihood", low_count)

        with c4:
            metric_card(
                "Average Class 1 Probability",
                f"{average_probability:.1f}%"
            )

        st.markdown("---")

        if not history_df.empty:

            st.markdown("### Prediction Analytics")

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:

                st.markdown("#### Prediction Distribution")

                chart_data = pd.DataFrame({
                    "Prediction": [
                        "Higher likelihood",
                        "Lower likelihood"
                    ],
                    "Count": [
                        high_count,
                        low_count
                    ]
                })

                fig = px.pie(
                    chart_data,
                    names="Prediction",
                    values="Count",
                    hole=0.65
                )

                fig.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    margin=dict(t=20, b=20, l=20, r=20),
                    legend_title_text=""
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with chart_col2:

                st.markdown("#### Prediction Counts")

                fig2 = px.bar(
                    chart_data,
                    x="Prediction",
                    y="Count",
                    text="Count"
                )

                fig2.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    showlegend=False,
                    xaxis_title="Prediction",
                    yaxis_title="Number of Records",
                    margin=dict(t=20, b=20)
                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True
                )

            st.markdown("### Recent Patient Predictions")

            recent_df = history_df[
                [
                    "patient_name",
                    "age",
                    "prediction_result",
                    "probability",
                    "created_at"
                ]
            ].head(5)

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No prediction records are available yet. "
                "Create your first prediction to populate the dashboard."
            )

    except Exception as e:

        st.error(f"Unable to load dashboard: {e}")


# =====================================================
# NEW PREDICTION PAGE
# =====================================================

elif selected_page == "New Prediction":

    page_header(
        "New Patient Prediction",
        "Enter patient details and health parameters to generate a model prediction."
    )

    st.info(
        "Please enter the patient's information accurately. "
        "All submitted predictions are saved to the database."
    )

    with st.form("prediction_form"):

        st.markdown(
            '<div class="section-heading">01 · Personal Information</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            patient_name = st.text_input(
                "Patient Name",
                placeholder="Enter patient name"
            )

            age = st.slider(
                "Age",
                18, 100, 40
            )

        with col2:

            sex = st.selectbox(
                "Sex",
                ["M", "F"]
            )

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">02 · Heart Health Parameters</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            chest_pain = st.selectbox(
                "Chest Pain Type",
                ["ATA", "NAP", "TA", "ASY"]
            )

            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=200,
                value=120
            )

            cholesterol = st.number_input(
                "Cholesterol (mg/dL)",
                min_value=100,
                max_value=600,
                value=200
            )

            fasting_bs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL",
                [0, 1]
            )

        with col2:

            resting_ecg = st.selectbox(
                "Resting ECG",
                ["Normal", "ST", "LVH"]
            )

            max_hr = st.slider(
                "Maximum Heart Rate",
                60, 220, 150
            )

            exercise_angina = st.selectbox(
                "Exercise-Induced Angina",
                ["Y", "N"]
            )

            old_peak = st.slider(
                "Oldpeak (ST Depression)",
                0.0, 6.0, 1.0
            )

            st_slope = st.selectbox(
                "ST Slope",
                ["Up", "Flat", "Down"]
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Generate Prediction"
        )

    # ---------------- PREDICTION ----------------

    if submitted:

        if not patient_name.strip():

            st.warning("Please enter the patient name.")

        else:

            try:

                raw_input = {
                    "Age": age,
                    "RestingBP": resting_bp,
                    "Cholesterol": cholesterol,
                    "FastingBS": fasting_bs,
                    "MaxHR": max_hr,
                    "Oldpeak": old_peak,
                    "Sex_" + sex: 1,
                    "ChestPainType_" + chest_pain: 1,
                    "RestingECG_" + resting_ecg: 1,
                    "ExerciseAngina_" + exercise_angina: 1,
                    "ST_Slope_" + st_slope: 1
                }

                input_df = pd.DataFrame([raw_input])

                for col in columns:

                    if col not in input_df.columns:
                        input_df[col] = 0

                input_df = input_df[columns]

                scaled_input = scaler.transform(input_df)

                prediction = int(
                    model.predict(scaled_input)[0]
                )

                class_index = list(model.classes_).index(1)

                probability = float(
                    model.predict_proba(scaled_input)[0][class_index]
                )

                probability_percent = probability * 100

                if prediction == 1:

                    prediction_result = "Higher likelihood"
                    result_color = "#C0392B"

                else:

                    prediction_result = "Lower likelihood"
                    result_color = "#16834A"

                # Save to Supabase

                patient_data = {
                    "patient_name": patient_name.strip(),
                    "age": int(age),
                    "sex": sex,
                    "chest_pain_type": chest_pain,
                    "resting_bp": int(resting_bp),
                    "cholesterol": int(cholesterol),
                    "fasting_bs": int(fasting_bs),
                    "resting_ecg": resting_ecg,
                    "max_hr": int(max_hr),
                    "exercise_angina": exercise_angina,
                    "oldpeak": float(old_peak),
                    "st_slope": st_slope,
                    "prediction": prediction,
                    "prediction_result": prediction_result,
                    "probability": round(probability_percent, 2)
                }

                supabase.table(
                    "patient_history"
                ).insert(patient_data).execute()

                st.success(
                    "Prediction generated and saved successfully!"
                )

                # ---------------- RESULTS ----------------

                st.markdown("---")

                st.markdown(
                    '<div class="section-heading">03 · Prediction Results</div>',
                    unsafe_allow_html=True
                )

                c1, c2 = st.columns(2)

                with c1:

                    result_card(
                        "Patient",
                        patient_name.strip()
                    )

                with c2:

                    result_card(
                        "Prediction",
                        prediction_result,
                        result_color
                    )

                gauge_col, detail_col = st.columns([1, 1])

                with gauge_col:

                    st.markdown("#### Model Probability")

                    fig = make_gauge(probability_percent)

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                with detail_col:

                    st.markdown("#### Patient Summary")

                    summary = pd.DataFrame({
                        "Parameter": [
                            "Age",
                            "Sex",
                            "Chest Pain",
                            "Resting BP",
                            "Cholesterol",
                            "Fasting BS",
                            "Resting ECG",
                            "Maximum HR",
                            "Exercise Angina",
                            "Oldpeak",
                            "ST Slope"
                        ],
                        "Value": [
                            age,
                            sex,
                            chest_pain,
                            resting_bp,
                            cholesterol,
                            fasting_bs,
                            resting_ecg,
                            max_hr,
                            exercise_angina,
                            old_peak,
                            st_slope
                        ]
                    })

                    st.dataframe(
                        summary,
                        use_container_width=True,
                        hide_index=True
                    )

                st.caption(
                    "The percentage is the model's estimated probability "
                    "for class 1. It is not a clinically validated "
                    "measure of actual heart disease risk."
                )

                st.warning(
                    "This application is for educational purposes. "
                    "Its prediction is not a medical diagnosis and "
                    "must not replace professional medical advice."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# =====================================================
# PATIENT HISTORY PAGE
# =====================================================

elif selected_page == "Patient History":

    page_header(
        "Patient History",
        "Search, review and download previously saved prediction records."
    )

    try:

        history_df = get_history()

        if history_df.empty:

            st.info("No patient records found.")

        else:

            # Search and filters

            st.markdown("### Search and Filters")

            filter_col1, filter_col2 = st.columns(2)

            with filter_col1:

                search_name = st.text_input(
                    "Search by patient name",
                    placeholder="Enter patient name"
                )

            with filter_col2:

                risk_filter = st.selectbox(
                    "Filter by prediction",
                    [
                        "All",
                        "Higher likelihood",
                        "Lower likelihood"
                    ]
                )

            filtered_df = history_df.copy()

            if search_name.strip():

                filtered_df = filtered_df[
                    filtered_df["patient_name"].str.contains(
                        search_name.strip(),
                        case=False,
                        na=False
                    )
                ]

            if risk_filter == "Higher likelihood":

                filtered_df = filtered_df[
                    filtered_df["prediction"] == 1
                ]

            elif risk_filter == "Lower likelihood":

                filtered_df = filtered_df[
                    filtered_df["prediction"] == 0
                ]

            st.markdown("---")

            # History metrics

            c1, c2, c3 = st.columns(3)

            with c1:
                metric_card(
                    "Total Records",
                    len(filtered_df)
                )

            with c2:
                metric_card(
                    "Higher Likelihood",
                    int((filtered_df["prediction"] == 1).sum())
                )

            with c3:
                metric_card(
                    "Lower Likelihood",
                    int((filtered_df["prediction"] == 0).sum())
                )

            st.markdown("---")

            st.markdown("### Patient Records")

            display_columns = [
                "id",
                "patient_name",
                "age",
                "sex",
                "chest_pain_type",
                "resting_bp",
                "cholesterol",
                "fasting_bs",
                "resting_ecg",
                "max_hr",
                "exercise_angina",
                "oldpeak",
                "st_slope",
                "prediction_result",
                "probability",
                "created_at"
            ]

            st.dataframe(
                filtered_df[display_columns],
                use_container_width=True,
                hide_index=True
            )

            csv_data = filtered_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Patient History",
                data=csv_data,
                file_name="patient_history.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(f"Unable to load patient history: {e}")


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        HEARTCARE · MACHINE LEARNING PROJECT
        <br>
        Built with Python, Streamlit and Supabase
    </div>
    """,
    unsafe_allow_html=True
)
