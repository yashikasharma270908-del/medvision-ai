
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from expert_system import analyze_health_data
from rule_engine import run_rule_engine

st.set_page_config(
    page_title="MedVision AI",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 MedVision AI")
st.subheader("Intelligent Healthcare Assistant")

st.write(
    "An educational project combining machine learning, "
    "a knowledge base, and an explainable rule engine."
)

st.warning(
    "Educational demonstration only. This application is not "
    "a medical device and cannot diagnose diseases."
)

MODEL_PATH = Path("models/heart_disease_model.joblib")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

try:
    saved_data = joblib.load(MODEL_PATH)
    model = saved_data["model"]
    feature_names = saved_data["feature_names"]
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

st.divider()
st.header("Enter Sample Health Data")

with st.form("health_data_form"):

    st.subheader("Personal Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 1, 120, 50)

    with col2:
        sex = st.selectbox(
            "Sex (dataset coding)",
            [0, 1],
            format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
        )

    with col3:
        cp = st.selectbox("Chest Pain Type (dataset code)", [0, 1, 2, 3])

    st.subheader("Measured Values")
    col4, col5, col6 = st.columns(3)

    with col4:
        trestbps = st.number_input(
            "Resting Blood Pressure", 50, 250, 120
        )

    with col5:
        chol = st.number_input("Cholesterol", 50, 700, 200)

    with col6:
        thalach = st.number_input("Maximum Heart Rate", 50, 250, 150)

    st.subheader("Additional Dataset Features")
    col7, col8, col9 = st.columns(3)

    with col7:
        fbs = st.selectbox("Fasting Blood Sugar (dataset code)", [0, 1])

    with col8:
        restecg = st.selectbox("Resting ECG (dataset code)", [0, 1, 2])

    with col9:
        exang = st.selectbox(
            "Exercise-Induced Angina (dataset code)", [0, 1]
        )

    col10, col11, col12 = st.columns(3)

    with col10:
        oldpeak = st.number_input(
            "Oldpeak", min_value=0.0, max_value=10.0,
            value=1.0, step=0.1
        )

    with col11:
        slope = st.selectbox("Slope (dataset code)", [0, 1, 2])

    with col12:
        ca = st.selectbox("Major Vessels (dataset code)", [0, 1, 2, 3])

    thal = st.selectbox("Thal (dataset code)", [0, 1, 2, 3])

    submitted = st.form_submit_button(
        "Run Experimental Analysis",
        use_container_width=True
    )

if submitted:
    input_values = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    st.divider()
    st.header("Analysis Results")

    try:
        input_df = pd.DataFrame(
            [[input_values[name] for name in feature_names]],
            columns=feature_names
        )

        prediction = model.predict(input_df)[0]

        st.subheader("Machine Learning Output")

        if prediction == 1:
            st.warning(
                "The experimental model assigned this sample "
                "to its positive class."
            )
        else:
            st.info(
                "The experimental model assigned this sample "
                "to its negative class."
            )

        st.caption(
            "This classification is experimental and is not a "
            "medical diagnosis or an individual's clinical risk."
        )

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(input_df)[0]

            st.subheader("Experimental Model Class Scores")
            score_columns = st.columns(len(scores))

            for index, score in enumerate(scores):
                with score_columns[index]:
                    st.metric(
                        f"Class {model.classes_[index]}",
                        f"{score * 100:.1f}%"
                    )

            st.caption(
                "Class scores are not calibrated clinical probabilities."
            )

    except Exception as error:
        st.error(f"Could not run the model: {error}")

    st.divider()
    st.subheader("Expert System Feedback")

    try:
        for finding in analyze_health_data(input_values):
            st.info(finding)
    except Exception as error:
        st.error(f"Expert system error: {error}")

    st.divider()
    st.subheader("Explainable Rule Engine")

    try:
        rule_results = run_rule_engine(input_values)

        for result in rule_results:
            with st.expander(
                f"{result['rule']} — {result['status']}"
            ):
                st.write(result["message"])

    except Exception as error:
        st.error(f"Rule engine error: {error}")

st.divider()
st.caption(
    "MedVision AI | Machine Learning + Expert System + Knowledge Base"
)
st.caption(
    "The model and demo rules are not clinically validated. "
    "Do not use their outputs to make healthcare decisions."
)
