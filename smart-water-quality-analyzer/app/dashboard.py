"""
Interactive dashboard for the Smart Water Quality Analyzer.
"""

import sys
from pathlib import Path

import streamlit as st


# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------
# IMPORT PREDICTION FUNCTION
# ---------------------------------------------------------

from src.predict import predict_water_quality


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Smart Water Quality Analyzer",
    page_icon="💧",
    layout="centered"
)


# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.title("💧 Smart Water Quality Analyzer")

st.write(
    """
    Enter the measured water-quality parameters below to
    classify the water quality using the trained machine
    learning model.
    """
)


# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

st.header("Water Quality Parameters")


pH = st.number_input(
    "pH",
    min_value=0.0,
    max_value=14.0,
    value=7.2,
    step=0.01
)


dissolved_oxygen = st.number_input(
    "Dissolved Oxygen (mg/L)",
    min_value=0.0,
    value=6.0,
    step=0.01
)


bod5 = st.number_input(
    "BOD5 (mg/L)",
    min_value=0.0,
    value=1.5,
    step=0.01
)


cod = st.number_input(
    "COD (mg/L)",
    min_value=0.0,
    value=20.0,
    step=0.01
)


turbidity = st.number_input(
    "Turbidity (NTU)",
    min_value=0.0,
    value=1.5,
    step=0.01
)


tds = st.number_input(
    "TDS (mg/L)",
    min_value=0.0,
    value=450.0,
    step=0.1
)


nitrate = st.number_input(
    "Nitrate (mg/L)",
    min_value=0.0,
    value=18.0,
    step=0.01
)


temperature = st.number_input(
    "Temperature (°C)",
    min_value=-50.0,
    max_value=100.0,
    value=23.0,
    step=0.1
)


# ---------------------------------------------------------
# PREDICTION BUTTON
# ---------------------------------------------------------

st.divider()

predict_button = st.button(
    "🔍 Analyze Water Quality",
    use_container_width=True
)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if predict_button:

    input_data = {

        "pH": pH,

        "Dissolved_Oxygen_mg_L":
            dissolved_oxygen,

        "BOD5_mg_L":
            bod5,

        "COD_mg_L":
            cod,

        "Turbidity_NTU":
            turbidity,

        "TDS_mg_L":
            tds,

        "Nitrate_mg_L":
            nitrate,

        "Temperature_C":
            temperature
    }

    try:

        prediction = predict_water_quality(
            input_data
        )

        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.divider()

        st.header("Water Quality Result")

        if prediction == "Good":

            st.success(
                "Water Quality: GOOD"
            )

        elif prediction == "Moderate":

            st.warning(
                "Water Quality: MODERATE"
            )

        elif prediction == "Poor":

            st.error(
                "Water Quality: POOR"
            )

        else:

            st.info(
                f"Predicted Category: {prediction}"
            )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )