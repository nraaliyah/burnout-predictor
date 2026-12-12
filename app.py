"""
FYP: Burnout Risk Prediction - Live Prediction (Streamlit)
Run:  streamlit run app.py
Needs burnout_fnn.joblib in the same folder (made by export_for_powerbi.py).
Nothing is saved: every prediction stays in memory only.
Layout: the input form is on the left and the result is on the right,
so the user does not need to scroll to see the result.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Burnout Risk Predictor", page_icon="🎓", layout="wide")

LEVELS = ["Low", "Medium", "High"]
COLORS = {"Low": "#2E8B57", "Medium": "#F2A93B", "High": "#D64545"}
LEVEL_CODE = {"Low": 0, "Medium": 1, "High": 2}      # stress level
QUALITY_CODE = {"Poor": 0, "Average": 1, "Good": 2}  # sleep and internet quality


@st.cache_resource
def load_model():
    art = joblib.load("burnout_fnn.joblib")
    return art["model"], art["scaler"], art["features"]


try:
    model, scaler, features = load_model()
except FileNotFoundError:
    st.error("burnout_fnn.joblib not found. Run export_for_powerbi.py first and keep the file "
             "in the same folder as app.py.")
    st.stop()

# ---------------- Page header ----------------
st.title("🎓 Student Burnout Risk Predictor")
st.caption("Live prediction using the best model from the FYP: Feedforward Neural Network (FNN)")

left, right = st.columns([3, 2], gap="large")

# ---------------- Left: input form ----------------
with left:
    with st.form("student_form"):
        st.subheader("Enter student information")
        c1, c2, c3 = st.columns(3)

        with c1:
            stress = st.selectbox("Stress level", ["Low", "Medium", "High"], index=1, key="stress")
            academic = st.slider("Academic pressure (1-10)", 1, 10, 5, key="academic")
            depression = st.slider("Depression score (1-10)", 1, 10, 5, key="depression")
            anxiety = st.slider("Anxiety score (1-10)", 1, 10, 5, key="anxiety")
        with c2:
            social = st.slider("Social support (1-10)", 1, 10, 5, key="social")
            financial = st.slider("Financial stress (1-10)", 1, 10, 5, key="financial")
            sleep_hours = st.slider("Daily sleep hours", 4.0, 9.0, 6.5, step=0.1, key="sleep_hours")
            screen = st.slider("Screen time hours", 1.0, 12.0, 6.5, step=0.1, key="screen")
        with c3:
            attendance = st.slider("Attendance (%)", 50.0, 100.0, 75.0, step=1.0, key="attendance")
            sleep_quality = st.selectbox("Sleep quality", ["Poor", "Average", "Good"], index=1, key="sleep_quality")
            internet = st.selectbox("Internet quality", ["Poor", "Average", "Good"], index=1, key="internet")
            gender = st.selectbox("Gender", ["Female", "Male", "Other"], key="gender")

        submitted = st.form_submit_button("Predict burnout risk", type="primary", use_container_width=True)

# ---------------- Right: prediction result ----------------
with right:
    st.subheader("Prediction result")

    if not submitted:
        st.info("Fill in the form and click **Predict burnout risk**. The result will appear here.")
    else:
        # Same encoding as the preprocessing step
        row = {
            "stress_level": LEVEL_CODE[stress],
            "academic_pressure_score": academic,
            "depression_score": depression,
            "anxiety_score": anxiety,
            "social_support_score": social,
            "financial_stress_score": financial,
            "daily_sleep_hours": sleep_hours,
            "screen_time_hours": screen,
            "attendance_percentage": attendance,
            "internet_quality": QUALITY_CODE[internet],
            "gender_Male": 1 if gender == "Male" else 0,
            "sleep_quality": QUALITY_CODE[sleep_quality],
        }
        X = pd.DataFrame([row])[features]          # same column order as training
        X_scaled = scaler.transform(X)             # same Min-Max scaling as training
        proba = model.predict_proba(X_scaled)[0]
        level = LEVELS[int(proba.argmax())]

        st.markdown(
            f"<div style='padding:16px;border-radius:12px;background:{COLORS[level]};"
            f"color:white;text-align:center;font-size:26px;font-weight:700;'>"
            f"Predicted burnout level: {level}</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        m1, m2, m3 = st.columns(3)
        m1.metric("Low", f"{proba[0] * 100:.1f}%")
        m2.metric("Medium", f"{proba[1] * 100:.1f}%")
        m3.metric("High", f"{proba[2] * 100:.1f}%")
        st.bar_chart(pd.DataFrame({"Probability": proba}, index=LEVELS), height=190)

        if level == "High":
            st.error("Recommendation: refer this student for a counselling session.")
        elif level == "Medium":
            st.warning("Recommendation: monitor this student and offer support if the score gets worse.")
        else:
            st.success("Recommendation: no action needed now. Keep monitoring during the semester.")

        if level != "High" and proba[2] >= 0.40:
            st.info("Note: the probability of High burnout is 40% or more, so a lecturer may still "
                    "want to check this student.")

st.divider()
st.caption(
    "Demo only. The model was trained on a synthetic dataset with a rule-based burnout label, "
    "so results show how the method works and are not a medical or real-life diagnosis. "
    "Nothing you enter here is saved."
)
