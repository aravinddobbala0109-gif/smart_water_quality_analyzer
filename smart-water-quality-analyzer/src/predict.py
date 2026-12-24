"""
Prediction module for the Smart Water Quality Analyzer.

Loads the trained SVM model and predicts the water quality
category from user-provided water-quality parameters.
"""

from pathlib import Path

import joblib

from .preprocessing import prepare_input


# ---------------------------------------------------------
# MODEL PATH
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "model" / "water_quality_svm.pkl"


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

def load_model():
    """
    Load the trained water-quality classification model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

def predict_water_quality(input_data):
    """
    Predict water quality category.

    Parameters
    ----------
    input_data : dict
        Dictionary containing the 8 water-quality parameters.

    Returns
    -------
    str
        Predicted water-quality category.
    """

    # Prepare input
    X = prepare_input(input_data)

    # Load trained model
    model = load_model()

    # Generate prediction
    prediction = model.predict(X)

    return prediction[0]


# ---------------------------------------------------------
# MAIN TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    sample_input = {
        "pH": 7.2,
        "Dissolved_Oxygen_mg_L": 6.0,
        "BOD5_mg_L": 1.5,
        "COD_mg_L": 20.0,
        "Turbidity_NTU": 1.5,
        "TDS_mg_L": 450.0,
        "Nitrate_mg_L": 18.0,
        "Temperature_C": 23.0
    }

    result = predict_water_quality(sample_input)

    print("=" * 60)
    print("SMART WATER QUALITY ANALYZER")
    print("=" * 60)

    print("\nInput values:")

    for feature, value in sample_input.items():
        print(f"{feature}: {value}")

    print("\nPredicted Water Quality:")
    print(f">>> {result}")

    print("=" * 60)