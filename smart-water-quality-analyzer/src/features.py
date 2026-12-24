"""
Feature definitions for the Smart Water Quality Analyzer.
"""

# The exact feature order used during model training.
FEATURE_COLUMNS = [
    "pH",
    "Dissolved_Oxygen_mg_L",
    "BOD5_mg_L",
    "COD_mg_L",
    "Turbidity_NTU",
    "TDS_mg_L",
    "Nitrate_mg_L",
    "Temperature_C"
]


def get_feature_columns():
    """
    Return the feature columns in the exact order
    expected by the trained model.
    """
    return FEATURE_COLUMNS.copy()