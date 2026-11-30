# Sprint 4
# Step 1: Build Prediction Pipeline
# Step 2: Build Streamlit Frontend

from pathlib import Path
# type: ignore
import joblib
import pandas as pd
import streamlit as st


# Load Saved Artifacts

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
final_model = joblib.load(ARTIFACTS_DIR / "final_model.joblib")


# Helper Function

def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


# Prediction Function

def predict_energy_consumption(
    date,
    time,
    load_type,
    lagging_current_reactive_power_kvarh,
    leading_current_reactive_power_kvarh,
    lagging_current_power_factor,
    leading_current_power_factor,
    co2_emissions,
):

    # Date Features

    day_of_week = date.strftime("%A")

    weekstatus = (
        "Weekend"
        if date.weekday() >= 5
        else "Weekday"
    )

    month = date.month
    quarter = (month - 1) // 3 + 1
    season = get_season(month)

    # Time Features
    hour = time.hour
    minute = time.minute
    nsm = hour * 3600 + minute * 60

    # Create Input DataFrame
    input_df = pd.DataFrame({
        "weekstatus": [weekstatus],
        "day_of_week": [day_of_week],
        "nsm": [nsm],
        "load_type": [load_type],
        "lagging_current_reactive_power_kvarh": [
            lagging_current_reactive_power_kvarh
        ],
        "leading_current_reactive_power_kvarh": [
            leading_current_reactive_power_kvarh
        ],
        "lagging_current_power_factor": [
            lagging_current_power_factor
        ],
        "leading_current_power_factor": [
            leading_current_power_factor
        ],
        "co2_emissions": [
            co2_emissions
        ],
        "hour": [hour],
        "month": [month],
        "quarter": [quarter],
        "season": [season]

    })

    # Preprocess

    input_processed = pd.DataFrame(
        preprocessor.transform(input_df),
        columns=preprocessor.get_feature_names_out(),
    )

    # Predict

    prediction = final_model.predict(input_processed)

    return prediction[0]


# Streamlit Configuration

st.set_page_config(
    page_title="Steel Industry Energy Consumption Prediction",
    layout="centered"
)

st.title("Steel Industry Energy Consumption Prediction")

st.write(
    """
    Predict the energy consumption of a steel manufacturing
    process using operational parameters.
    """
)

st.divider()


# User Inputs
st.subheader("Operational Information")

col1, col2 = st.columns(2)

with col1:
    date = st.date_input("Date")

with col2:
    time = st.time_input("Time")

load_type = st.selectbox(
    "Load Type",
    [
        "Light_Load",
        "Medium_Load",
        "Maximum_Load"
    ]
)

st.divider()

st.subheader("Electrical Parameters")

col1, col2 = st.columns(2)

with col1:

    lagging_current_reactive_power_kvarh = st.number_input(
        "Lagging Reactive Power (kVarh)",
        min_value=0.0,
        format="%.2f"
    )

    lagging_current_power_factor = st.slider(
        "Lagging Power Factor",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

with col2:

    leading_current_reactive_power_kvarh = st.number_input(
        "Leading Reactive Power (kVarh)",
        min_value=0.0,
        format="%.2f"
    )

    leading_current_power_factor = st.slider(
        "Leading Power Factor",
        min_value=0.0,
        max_value=100.0,
        value=98.0
    )

co2_emissions = st.number_input(
    "CO₂ Emissions",
    min_value=0.0,
    format="%.3f"
)

st.divider()


# Prediction

if st.button(
    "Predict Energy Consumption",
    use_container_width=True
):

    prediction = predict_energy_consumption(
        date=date,
        time=time,
        load_type=load_type,
        lagging_current_reactive_power_kvarh=lagging_current_reactive_power_kvarh,
        leading_current_reactive_power_kvarh=leading_current_reactive_power_kvarh,
        lagging_current_power_factor=lagging_current_power_factor,
        leading_current_power_factor=leading_current_power_factor,
        co2_emissions=co2_emissions
    )

    st.success(
        f"Predicted Energy Consumption: {prediction:.2f} kWh"
    )